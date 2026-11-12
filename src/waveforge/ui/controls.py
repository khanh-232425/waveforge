"""Widgets edit the same validated configuration consumed by batch execution."""

from dataclasses import replace
from typing import Literal, cast

import streamlit as st

from waveforge.config import FeatureConfig, PipelineConfig, PreprocessConfig, StageConfig

KINDS = {
    "speed": "Speed (changes pitch)",
    "stretch": "Time stretch (preserves pitch approximately)",
    "noise": "White noise",
    "rir": "Room impulse response",
    "fade": "FadeOutIn",
    "specaugment": "SpecAugment",
}


def config_controls(base: PipelineConfig, revision: int) -> PipelineConfig:
    prefix = f"cfg-{revision}"

    def number(label: str, value: int | float, key: str) -> int | float:
        return st.number_input(
            label,
            value=value,
            key=f"{prefix}-{key}",
            format="%d" if isinstance(value, int) else "%.10g",
        )

    def select(label: str, options: list[str], value: str, key: str) -> str:
        return st.selectbox(label, options, index=options.index(value), key=f"{prefix}-{key}")

    def flag(label: str, value: bool, key: str) -> bool:
        return st.checkbox(label, value=value, key=f"{prefix}-{key}")

    seed = int(number("Root seed (change to reroll)", base.seed, "seed"))
    with st.expander("Preprocessing: trim → channels → resample → normalize", expanded=False):
        p = base.preprocess
        sr = int(number("Target sample rate Hz (0 = preserve)", p.sample_rate or 0, "sr"))
        start = float(number("Trim start (seconds)", p.trim_start, "start"))
        end = float(number("Trim end (seconds; 0 = recording end)", p.trim_end or 0.0, "end"))
        channels = select("Channels", ["preserve", "mono", "select"], p.channels, "channels")
        index = int(number("Selected channel index (zero based)", p.channel_index, "channel"))
        norm = select("Waveform normalization", ["none", "peak", "rms"], p.normalization, "wnorm")
        target = float(number("Normalization target amplitude", p.target, "target"))
        pre = PreprocessConfig(sr or None, start, end or None, channels, index, norm, target)
    with st.expander("Spectrogram parameters", expanded=True):
        f = base.features
        rep = select("Representation", ["stft", "mel", "logmel"], f.representation, "rep")
        scaling = select("DFT scaling", ["magnitude", "power"], f.scaling, "scaling")
        n_fft = int(number("FFT size (samples)", f.n_fft, "fft"))
        win = int(number("Window length (samples)", f.win_length, "win"))
        hop = int(number("Hop length (samples)", f.hop_length, "hop"))
        window = select(
            "Periodic window", ["hann", "hamming", "boxcar", "blackman"], f.window, "window"
        )
        center = flag("Center frames", f.center, "center")
        pad = select("Center padding", ["constant", "reflect", "edge"], f.pad_mode, "pad")
        short = select("Short noncentered signal", ["reject", "pad"], f.short_policy, "short")
        mels = int(number("Mel bins", f.n_mels, "mels"))
        fmin = float(number("Minimum Mel frequency (Hz)", f.fmin, "fmin"))
        fmax = float(number("Maximum Mel frequency (Hz; 0 = Nyquist)", f.fmax or 0.0, "fmax"))
        scale = select("Mel scale", ["slaney", "htk"], f.mel_scale, "mel_scale")
        melnorm = select("Mel filter normalization", ["slaney", "none"], f.mel_norm, "mel_norm")
        log = select("Log-Mel logarithm", ["db", "ln"], f.log, "log")
        peak = flag("Use peak dB reference", f.reference == "peak", "peak")
        reference = float(
            number(
                "Fixed dB reference",
                1.0 if f.reference == "peak" else float(f.reference),
                "reference",
            )
        )
        floor = float(number("Log floor (linear units)", f.floor, "floor"))
        clip = flag("Clip exported dB dynamic range", f.top_db is not None, "clip")
        top = float(number("Dynamic range (dB)", f.top_db if f.top_db is not None else 80.0, "top"))
        fnorm = select(
            "Feature normalization over valid frames",
            ["none", "per_channel", "per_bin"],
            f.normalization,
            "fnorm",
        )
        eps = float(number("Feature normalization epsilon", f.norm_epsilon, "eps"))
        features = FeatureConfig(
            representation=rep,
            n_fft=n_fft,
            win_length=win,
            hop_length=hop,
            window=window,
            center=center,
            pad_mode=cast(Literal["constant", "reflect", "edge"], pad),
            short_policy=short,
            scaling=scaling,
            n_mels=mels,
            fmin=fmin,
            fmax=fmax or None,
            mel_scale=scale,
            mel_norm=melnorm,
            log=log,
            reference="peak" if peak else reference,
            floor=floor,
            top_db=top if clip else None,
            normalization=fnorm,
            norm_epsilon=eps,
        )
    st.caption(
        "Add stages in execution order. Waveform stages must precede "
        "SpecAugment. Stable IDs remain unchanged when reordered."
    )
    order = st.text_input(
        "Ordered stage IDs (comma separated)",
        ",".join(s.id for s in base.stages),
        key=f"{prefix}-order",
    )
    st.caption(
        "For new stages use speed, stretch, noise, rir, fade, specaugment as "
        "IDs. Advanced JSON supports repeated methods with distinct IDs."
    )
    old = {s.id: s for s in base.stages}
    stages = []
    for stage_id in [v.strip() for v in order.split(",") if v.strip()]:
        if stage_id not in old and stage_id not in KINDS:
            raise ValueError(f"Unknown new stage ID: {stage_id}; use one of {list(KINDS)}")
        s = old.get(stage_id) or StageConfig(stage_id, stage_id, enabled=stage_id != "rir")
        key = f"stage-{stage_id}"
        with st.expander(f"{stage_id}: {KINDS[s.kind]}"):
            enabled = flag("Enabled", s.enabled, key + "enabled")
            probability = float(
                number("Participation probability [0, 1]", s.probability, key + "p")
            )
            changes: dict = {"enabled": enabled, "probability": probability}
            if s.kind in {"speed", "stretch"}:
                mode = select(
                    "Rate sampling",
                    ["fixed", "discrete", "uniform"],
                    "discrete" if s.rates else "uniform" if s.rate_range else "fixed",
                    key + "rate_mode",
                )
                rate = float(number("Fixed rate", s.rate, key + "rate"))
                choices = st.text_input(
                    "Discrete rates (comma separated)",
                    ",".join(map(str, s.rates or (0.9, 1.1))),
                    key=prefix + key + "rates",
                )
                low = float(
                    number("Minimum rate", s.rate_range[0] if s.rate_range else 0.9, key + "low")
                )
                high = float(
                    number("Maximum rate", s.rate_range[1] if s.rate_range else 1.1, key + "high")
                )
                changes.update(
                    rate=rate,
                    rates=tuple(float(v) for v in choices.split(",")) if mode == "discrete" else (),
                    rate_range=(low, high) if mode == "uniform" else (),
                )
                if s.kind == "stretch":
                    for name in ("n_fft", "win_length", "hop_length"):
                        changes[name] = int(
                            number(f"Stretch {name} (samples)", getattr(s, name), key + name)
                        )
                    changes["window"] = select(
                        "Stretch window",
                        ["hann", "hamming", "boxcar", "blackman"],
                        s.window,
                        key + "window",
                    )
            elif s.kind == "noise":
                changes["noise_mode"] = select(
                    "Noise level mode", ["snr", "dbfs"], s.noise_mode, key + "mode"
                )
                changes["noise_db"] = float(number("Noise level (dB)", s.noise_db, key + "db"))
            elif s.kind == "rir":
                changes["rir_path"] = st.text_input(
                    "Local RIR audio path", s.rir_path, key=prefix + key + "path"
                )
                changes["rir_normalize"] = flag(
                    "Unit-energy RIR normalization", s.rir_normalize, key + "norm"
                )
                changes["wet"] = float(number("Wet fraction [0, 1]", s.wet, key + "wet"))
                changes["tail"] = select("Convolution tail", ["full", "trim"], s.tail, key + "tail")
            elif s.kind == "fade":
                st.caption(
                    "Research configuration: 16 segments, ratio 0.02. Linear "
                    "fades reach zero; overlaps multiply. Reference constructor used 4 / 0.03."
                )
                changes["segments"] = int(number("Fade segments", s.segments, key + "segments"))
                changes["ratio"] = float(
                    number("Segment ratio of stage input", s.ratio, key + "ratio")
                )
            else:
                for name in ("time_masks", "frequency_masks", "time_width", "frequency_width"):
                    changes[name] = int(
                        number(name.replace("_", " "), getattr(s, name), key + name)
                    )
                changes["fill"] = select(
                    "Mask fill policy", ["zero", "minimum", "constant"], s.fill, key + "fill"
                )
                changes["fill_value"] = float(
                    number("Constant fill (feature units)", s.fill_value, key + "value")
                )
                changes["shared_masks"] = flag(
                    "Share mask positions across channels", s.shared_masks, key + "shared"
                )
                st.caption(
                    "Zero dB is not silence. Masked features have no reconstructed waveform."
                )
            stages.append(replace(s, **changes))
    limit = int(
        number("Array / retained preview limit (MiB)", base.max_array_bytes // 1048576, "limit")
    )
    return PipelineConfig(
        seed=seed,
        preprocess=pre,
        features=features,
        stages=tuple(stages),
        max_array_bytes=limit * 1048576,
    )
