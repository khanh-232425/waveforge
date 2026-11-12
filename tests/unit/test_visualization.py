import numpy as np
import pytest

from waveforge.config import FeatureConfig
from waveforge.contracts import AudioBuffer
from waveforge.features import extract
from waveforge.visualization import heatmap_data, playback, statistics, waveform_points


def test_display_reduction_and_statistics_do_not_change_tensors():
    x = np.linspace(-2, 2, 10000, dtype=np.float32)[None, :]
    x[0, 123] = 7
    a = AudioBuffer(x.copy(), 8000, "display")
    times, points = waveform_points(a, 0, 100)
    assert len(points) <= 100 and points.max() == 7
    np.testing.assert_array_equal(points, a.samples[0, np.rint(times * 8000).astype(int)])
    stats = statistics(a)
    assert stats["mean"] == pytest.approx(x.astype(float).mean())
    assert stats["rms"] == pytest.approx(np.sqrt(np.mean(x.astype(float) ** 2)))
    _, gain = playback(a)
    assert gain < 1
    np.testing.assert_array_equal(a.samples, x)
    f = extract(a, FeatureConfig(n_mels=20))
    original = f.values.copy()
    t, z = heatmap_data(f, max_frames=3)
    assert z.shape == (20, 3) and t.size == 3
    np.testing.assert_array_equal(f.values, original)
    edges = np.linspace(0, f.values.shape[-1], 4, dtype=int)
    np.testing.assert_allclose(z[:, 0], original[0, :, : edges[1]].mean(axis=-1), atol=2e-5)
