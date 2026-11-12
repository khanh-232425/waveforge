"""Display-only adapters; full arrays remain the statistics and export source."""

import io
from typing import Any

import numpy as np
import plotly.graph_objects as go
import soundfile as sf
from numpy.typing import NDArray

from waveforge.contracts import AudioBuffer, FeatureTensor, FloatArray


def statistics(value: AudioBuffer | FeatureTensor) -> dict[str, Any]:
    x = value.samples if isinstance(value, AudioBuffer) else value.values
    out = {
        "shape": list(x.shape),
        "dtype": str(x.dtype),
        "finite": bool(np.isfinite(x).all()),
        "minimum": float(x.min()),
        "maximum": float(x.max()),
        "mean": float(x.mean(dtype=np.float64)),
        "std": float(x.std(dtype=np.float64)),
    }
    if isinstance(value, AudioBuffer):
        out["rms"] = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
        out["sample_rate_hz"] = value.sample_rate
        out["duration_seconds"] = value.duration
        out["peak_outside_playback_range"] = bool(np.max(np.abs(x)) > 1)
    return out


def waveform_points(
    audio: AudioBuffer, channel: int, max_points: int = 4000
) -> tuple[NDArray[np.float64], FloatArray]:
    """Preserve min/max of each bucket, ordered by their actual sample indices."""
    if max_points < 2:
        raise ValueError("max_points must be at least two")
    x = audio.samples[channel]
    if x.size <= max_points:
        indices = np.arange(x.size)
    else:
        edges = np.linspace(0, x.size, max_points // 2 + 1, dtype=int)
        indices = np.array(
            sorted(
                {
                    a + int(op(x[a:b]))
                    for a, b in zip(edges[:-1], edges[1:], strict=True)
                    for op in (np.argmin, np.argmax)
                }
            )
        )
    return indices.astype(np.float64) / audio.sample_rate, x[indices].copy()


def waveform_plot(
    audio: AudioBuffer, channel: int = 0, *, amplitude: float | None = None
) -> go.Figure:
    times, values = waveform_points(audio, channel)
    fig = go.Figure(go.Scatter(x=times, y=values, mode="lines", name=f"channel {channel}"))
    fig.update_layout(
        xaxis_title="Stage-local time (s)",
        yaxis_title="Amplitude (full scale = 1)",
        title="Waveform (min/max display reduction above 4,000 samples)",
    )
    if amplitude is not None:
        fig.update_yaxes(range=[-amplitude, amplitude])
    return fig


def heatmap_data(
    feature: FeatureTensor,
    channel: int = 0,
    *,
    start: int = 0,
    stop: int | None = None,
    max_frames: int = 512,
) -> tuple[NDArray[np.float64], FloatArray]:
    stop = feature.values.shape[-1] if stop is None else stop
    if not 0 <= start < stop <= feature.values.shape[-1] or max_frames < 1:
        raise ValueError("Select a nonempty valid frame range")
    values, times = feature.values[channel, :, start:stop], feature.times[start:stop]
    if values.shape[-1] <= max_frames:
        return times.copy(), values.copy()
    edges = np.linspace(0, values.shape[-1], max_frames + 1, dtype=int)
    reduced = np.stack(
        [
            values[:, a:b].mean(axis=-1, dtype=np.float64)
            for a, b in zip(edges[:-1], edges[1:], strict=True)
        ],
        axis=-1,
    ).astype(np.float32)
    return np.array(
        [times[a:b].mean() for a, b in zip(edges[:-1], edges[1:], strict=True)]
    ), reduced


def feature_plot(
    feature: FeatureTensor, channel: int = 0, *, limits: tuple[float, float] | None = None
) -> go.Figure:
    times, values = heatmap_data(feature, channel)
    is_mel = feature.metadata["representation"] != "stft"
    y = np.arange(values.shape[0]) if is_mel else feature.frequencies
    fig = go.Figure(
        go.Heatmap(
            x=times,
            y=y,
            z=values,
            zmin=None if limits is None else limits[0],
            zmax=None if limits is None else limits[1],
            colorbar={"title": feature.metadata["units"]},
        )
    )
    fig.update_layout(
        xaxis_title="Stage-local frame center (s)",
        yaxis_title="Mel bin (center Hz in ticks)" if is_mel else "Frequency (Hz)",
        title="Actual feature values (frame means for display above 512 frames)",
    )
    if is_mel:
        ticks = np.unique(np.linspace(0, values.shape[0] - 1, min(8, values.shape[0]), dtype=int))
        fig.update_yaxes(
            tickvals=ticks, ticktext=[f"{i}: {feature.frequencies[i]:.0f} Hz" for i in ticks]
        )
    return fig


def playback(audio: AudioBuffer) -> tuple[bytes, float]:
    gain = min(1.0, 0.99 / max(float(np.max(np.abs(audio.samples))), 1e-12))
    output = io.BytesIO()
    sf.write(output, (audio.samples * gain).T, audio.sample_rate, format="WAV", subtype="PCM_16")
    return output.getvalue(), gain
