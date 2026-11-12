"""Single execution path for previews, individual stages, and batch variants."""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from waveforge.audio import preprocess
from waveforge.augmentations import specaugment, waveform
from waveforge.config import PipelineConfig
from waveforge.contracts import AudioBuffer, FeatureTensor
from waveforge.features import extract

RNG_VERSION = "sha256-json-v1/PCG64"


@dataclass(frozen=True)
class RunContext:
    source_id: str
    content_sha256: str = ""
    segment_id: int = 0
    variant: int = 1

    def __post_init__(self) -> None:
        if (
            not self.source_id
            or type(self.segment_id) is not int
            or self.segment_id < 0
            or type(self.variant) is not int
            or self.variant < 0
        ):
            raise ValueError("Context requires source ID and nonnegative integer segment/variant")


def derive_seed(root: int, context: RunContext, stage_id: str, purpose: str) -> int:
    payload = [
        RNG_VERSION,
        root,
        context.source_id,
        context.content_sha256,
        context.segment_id,
        context.variant,
        stage_id,
        purpose,
    ]
    return int.from_bytes(
        hashlib.sha256(
            json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode()
        ).digest()[:16],
        "big",
    )


@dataclass
class PipelineResult:
    waveform: AudioBuffer
    features: FeatureTensor
    provenance: dict[str, Any]
    stages: dict[str, AudioBuffer | FeatureTensor] = field(default_factory=dict)


def run(
    audio: AudioBuffer,
    config: PipelineConfig,
    context: RunContext | None = None,
    *,
    retain: bool = False,
    augment: bool = True,
    preprocessed: bool = False,
) -> PipelineResult:
    context = context or RunContext(audio.source_id, audio.metadata.get("content_sha256", ""))
    if context.source_id != audio.source_id:
        raise ValueError("Context source_id must match audio source_id")
    current = (
        audio
        if preprocessed
        else preprocess(audio, config.preprocess, max_bytes=config.max_array_bytes)
    )
    kept: dict[str, AudioBuffer | FeatureTensor] = {}
    retained_bytes = 0

    def keep(name: str, value: AudioBuffer | FeatureTensor) -> None:
        nonlocal retained_bytes
        if retain:
            retained_bytes += (
                value.samples.nbytes if isinstance(value, AudioBuffer) else value.values.nbytes
            )
            if retained_bytes > config.max_array_bytes:
                raise ValueError(
                    "Preview intermediates exceed memory guard; shorten input or raise limit"
                )
            kept[name] = value

    keep("decoded", audio)
    keep("baseline", current)
    feature: FeatureTensor | None = None
    events: list[dict[str, Any]] = []
    for stage in config.stages:
        if stage.kind == "specaugment" and feature is None:
            feature = extract(current, config.features, config.max_array_bytes)
            keep("features", feature)
        gate_seed = derive_seed(config.seed, context, stage.id, "gate")
        parameter_seed = derive_seed(config.seed, context, stage.id, "parameters")
        draw = float(np.random.Generator(np.random.PCG64(gate_seed)).random())
        participates = augment and stage.enabled and draw < stage.probability
        reason = "baseline" if not augment else "disabled" if not stage.enabled else "probability"
        event: dict[str, Any] = {
            "id": stage.id,
            "kind": stage.kind,
            "enabled": stage.enabled,
            "probability": stage.probability,
            "gate_draw": draw,
            "gate_seed": gate_seed,
            "parameter_seed": parameter_seed,
            "participated": participates,
            "status": "applied" if participates else "skipped",
        }
        if participates:
            rng = np.random.Generator(np.random.PCG64(parameter_seed))
            if stage.kind == "specaugment":
                assert feature is not None
                feature, actual = specaugment(feature, stage, rng)
            else:
                current, actual = waveform(current, stage, rng, config.max_array_bytes)
            event["actual"] = actual
            if "skip_reason" in actual:
                event["status"] = "identity"
        else:
            event["skip_reason"] = reason
        keep(stage.id, feature if stage.kind == "specaugment" and feature is not None else current)
        events.append(event)
    if feature is None:
        feature = extract(current, config.features, config.max_array_bytes)
        keep("features", feature)
    provenance = {
        "schema_version": 1,
        "config_sha256": config.identity,
        "rng_version": RNG_VERSION,
        "root_seed": config.seed,
        "source_id": context.source_id,
        "content_sha256": context.content_sha256,
        "segment_id": context.segment_id,
        "variant": context.variant,
        "augmentation_enabled": augment,
        "stages": events,
        "waveform_is_pre_feature_augmentation": True,
    }
    return PipelineResult(current, feature, provenance, kept)
