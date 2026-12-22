"""Plot adapters use real arrays; reduction affects display only."""

import numpy as np
import plotly.graph_objects as go


def statistics(array: np.ndarray) -> dict:
    x = array.astype(np.float64)
    result = {
        "shape": str(array.shape),
        "dtype": str(array.dtype),
        "finite": bool(np.isfinite(x).all()),
        "min": float(x.min()),
        "max": float(x.max()),
        "mean": float(x.mean()),
        "std": float(x.std()),
    }
    if array.ndim == 2:
        result["rms"] = float(np.sqrt(np.mean(x**2)))
    return result


def waveform_figure(array: np.ndarray, sr: int, title: str, channel: int = 0) -> go.Figure:
    x = array[channel]
    fig = go.Figure()
    if len(x) <= 6000:
        fig.add_trace(go.Scattergl(x=np.arange(len(x)) / sr, y=x, mode="lines", name="amplitude"))
    else:
        edges = np.linspace(0, len(x), 3001, dtype=int)
        low = np.minimum.reduceat(x, edges[:-1])
        high = np.maximum.reduceat(x, edges[:-1])
        times = (edges[:-1] + edges[1:] - 1) / (2 * sr)
        fig.add_trace(go.Scattergl(x=times, y=low, mode="lines", name="bin minimum"))
        fig.add_trace(go.Scattergl(x=times, y=high, mode="lines", name="bin maximum"))
        title += " · min/max display reduction"
    fig.update_layout(
        title=title,
        xaxis_title="Time (s)",
        yaxis_title="Amplitude",
        height=260,
        margin=dict(l=20, r=20, t=45, b=30),
    )
    return fig


def feature_figure(
    array: np.ndarray,
    metadata: dict,
    title: str,
    channel: int = 0,
    limits: tuple[float, float] | None = None,
) -> go.Figure:
    # Plot a bounded first window, with a clear extent; never fabricate or average export data.
    matrix = array[channel, :, :800]
    mel = metadata["settings"]["representation"] in ("mel", "logmel")
    y = np.arange(matrix.shape[0]) if mel else metadata["frequencies_hz"]
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=metadata["times_seconds"][: matrix.shape[-1]],
            y=y,
            colorscale="Viridis",
            zmin=limits[0] if limits else None,
            zmax=limits[1] if limits else None,
            colorbar=dict(title=metadata["units"]),
        )
    )
    fig.update_layout(
        title=title + (" · first 800 frames" if array.shape[-1] > 800 else ""),
        xaxis_title="Time (s)",
        yaxis_title="Mel bin (centers in metadata)" if mel else "Frequency (Hz)",
        height=320,
        margin=dict(l=20, r=20, t=45, b=30),
    )
    return fig
