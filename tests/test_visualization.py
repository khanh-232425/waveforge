import numpy as np

from waveforge.visualization import feature_figure, statistics, waveform_figure


def test_display_reduction_uses_extrema_and_does_not_change_tensor():
    x = np.zeros((1, 12000), np.float32)
    x[0, 4001], x[0, 4002] = -9, 7
    original = x.copy()
    figure = waveform_figure(x, 16000, "Impulse pair")
    assert min(figure.data[0].y) == -9 and max(figure.data[1].y) == 7
    assert statistics(x)["rms"] == np.sqrt((81 + 49) / 12000)
    np.testing.assert_array_equal(x, original)


def test_feature_plot_uses_real_values_time_and_shared_limits():
    x = np.arange(2 * 8 * 900, dtype=np.float32).reshape(2, 8, 900)
    metadata = {
        "settings": {"representation": "mel"},
        "frequencies_hz": list(range(8)),
        "times_seconds": (np.arange(900) * 0.01).tolist(),
        "units": "Mel power",
    }
    figure = feature_figure(x, metadata, "Features", 1, (0, 15000))
    np.testing.assert_array_equal(figure.data[0].z, x[1, :, :800])
    np.testing.assert_allclose(figure.data[0].x, np.arange(800) * 0.01)
    assert figure.data[0].zmin == 0 and figure.data[0].zmax == 15000
    assert "Mel bin" in figure.layout.yaxis.title.text
