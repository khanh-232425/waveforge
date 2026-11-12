from dataclasses import replace

import numpy as np
import pytest

from waveforge.config import FeatureConfig
from waveforge.contracts import AudioBuffer
from waveforge.features import extract, logarithm, mel_bank, stft


def test_dft_and_coordinates():
    n, sr = 256, 8000
    tone = np.cos(2 * np.pi * 16 * np.arange(n) / n).astype(np.float32)[None, :]
    audio = AudioBuffer(tone, sr, "tone", 0.25)
    cfg = FeatureConfig(
        representation="stft",
        n_fft=n,
        win_length=n,
        hop_length=64,
        center=False,
        window="boxcar",
        scaling="magnitude",
    )
    complex_values = stft(audio, cfg)
    expected = np.sum(tone[0] * np.exp(-2j * np.pi * 16 * np.arange(n) / n))
    assert complex_values.dtype == np.complex64
    assert complex_values[0, 16, 0] == pytest.approx(expected, abs=1e-5)
    feat = extract(audio, cfg)
    assert feat.values.shape == (1, 129, 1)
    assert np.argmax(feat.values[0, :, 0]) == 16
    assert feat.frequencies[16] == 500
    assert feat.times[0] == (n - 1) / (2 * sr)
    np.testing.assert_allclose(
        extract(audio, replace(cfg, scaling="power")).values, feat.values**2, atol=1e-6
    )
    centered = extract(audio, replace(cfg, center=True))
    assert centered.values.shape[-1] == 5
    np.testing.assert_allclose(centered.times, np.arange(5) * 64 / sr)
    assert centered.metadata["source_offset_seconds"] == 0.25


def test_impulse_and_short_signal():
    x = np.zeros((2, 256), dtype=np.float32)
    x[:, 32] = [1, 2]
    cfg = FeatureConfig(
        representation="stft", n_fft=256, win_length=256, center=False, window="boxcar"
    )
    f = extract(AudioBuffer(x, 8000, "impulse"), cfg)
    np.testing.assert_allclose(f.values[0], 1, atol=1e-6)
    np.testing.assert_allclose(f.values[1], 4, atol=1e-6)
    a = AudioBuffer(np.zeros((1, 1), dtype=np.float32), 16000, "tiny")
    with pytest.raises(ValueError, match="Noncentered"):
        extract(a, cfg)
    assert extract(a, replace(cfg, short_policy="pad")).values.shape[-1] == 1
    assert np.isfinite(extract(a, FeatureConfig(n_mels=20)).values).all()


def test_mel_filters_and_logs():
    cfg = FeatureConfig(n_fft=1024, n_mels=20)
    weights, centers = mel_bank(16000, cfg)
    assert np.all(weights >= 0) and np.all(np.diff(centers) > 0)
    # Slaney triangle area normalization: numerical integration approximates unit area.
    np.testing.assert_allclose(weights.sum(axis=1) * 16000 / 1024, 1, atol=0.015)
    unscaled, _ = mel_bank(16000, replace(cfg, mel_norm="none"))
    assert unscaled.max() <= 1 and unscaled.max() > 0.9
    values = np.array([1, 10, 100], dtype=np.float32)
    np.testing.assert_allclose(logarithm(values, cfg)[0], [0, 10, 20], atol=1e-6)
    np.testing.assert_allclose(
        logarithm(values, replace(cfg, scaling="magnitude"))[0], [0, 20, 40], atol=1e-6
    )
    np.testing.assert_allclose(
        logarithm(values, replace(cfg, log="ln"))[0], np.log(values), atol=1e-6
    )
    silence, _ = logarithm(np.zeros(3, dtype=np.float32), cfg)
    np.testing.assert_allclose(silence, -100)
    assert logarithm(values, replace(cfg, reference="peak"))[1] == 100
    with pytest.raises(ValueError, match="Nyquist"):
        mel_bank(8000, replace(cfg, fmax=8000))
    with pytest.raises(ValueError, match="Empty Mel"):
        mel_bank(8000, replace(cfg, n_fft=8, win_length=8))


@pytest.mark.parametrize("mode", ["per_channel", "per_bin"])
def test_feature_normalization(mode):
    x = np.random.default_rng(42).normal(size=(2, 2000)).astype(np.float32)
    f = extract(AudioBuffer(x, 16000, "noise"), FeatureConfig(n_mels=20, normalization=mode))
    axes = (-2, -1) if mode == "per_channel" else (-1,)
    np.testing.assert_allclose(f.values.mean(axis=axes), 0, atol=2e-6)
    np.testing.assert_allclose(f.values.std(axis=axes), 1, atol=2e-6)
