from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from waveforge.augmentations import fade, fade_envelope, specaugment, waveform
from waveforge.config import FeatureConfig, PipelineConfig, StageConfig
from waveforge.contracts import AudioBuffer
from waveforge.features import extract
from waveforge.pipeline import RunContext, run

LIMIT = 16 * 1024 * 1024


def tone():
    t = np.arange(16000) / 16000
    x = (0.3 * np.sin(2 * np.pi * 400 * t)).astype(np.float32)
    return AudioBuffer(np.stack([x, x * 0.5]), 16000, "tone")


def apply(audio, config):
    return waveform(audio, config, np.random.default_rng(10), LIMIT)


@pytest.mark.parametrize("kind", ["speed", "stretch"])
def test_rates_and_pitch(kind):
    a = tone()
    same, _ = apply(a, StageConfig("r", kind))
    np.testing.assert_array_equal(same.samples, a.samples)
    y, actual = apply(a, StageConfig("r", kind, rate=1.25))
    assert y.samples.shape == (2, 12800)
    peak = np.argmax(abs(np.fft.rfft(y.samples[0, 1000:-1000]))) * 16000 / (12800 - 2000)
    assert abs(peak - (500 if kind == "speed" else 400)) < 4
    assert actual["rate"] == 1.25
    with pytest.raises(ValueError, match="Empty"):
        apply(a, StageConfig("r", kind, rate=1e9))
    with pytest.raises(ValueError, match="limit"):
        apply(a, StageConfig("r", kind, rate=1e-6))


def test_noise_snr_and_silence():
    a = tone()
    y, _ = apply(a, StageConfig("n", "noise", noise_db=20))
    ratio = np.sqrt(np.mean(a.samples.astype(float) ** 2, axis=1)) / np.sqrt(
        np.mean((y.samples - a.samples).astype(float) ** 2, axis=1)
    )
    np.testing.assert_allclose(20 * np.log10(ratio), 20, atol=1e-5)
    silence = replace(a, samples=np.zeros_like(a.samples))
    y, actual = apply(silence, StageConfig("n", "noise"))
    np.testing.assert_array_equal(y.samples, silence.samples)
    assert actual["silent_snr_channels"] == [0, 1]
    y, _ = apply(silence, StageConfig("n", "noise", noise_mode="dbfs", noise_db=-20))
    np.testing.assert_allclose(np.sqrt(np.mean(y.samples**2, axis=1)), 0.1, atol=1e-7)
    assert not np.array_equal(y.samples[0], y.samples[1])


@pytest.mark.parametrize(
    "length,expected", [(4, [1, 0, 0, 1]), (5, [1, 0, 0, 0.5, 1]), (6, [1, 0.5, 0, 0, 0.5, 1])]
)
def test_exact_fade_and_overlaps(length, expected):
    np.testing.assert_array_equal(fade_envelope(length), expected)
    x = np.ones((2, 20), dtype=np.float32)
    y = fade(x, [2, 2, 4], length)
    independent = np.ones(20)
    for start in [2, 2, 4]:
        for i, gain in enumerate(expected):
            independent[start + i] *= gain
    np.testing.assert_array_equal(y, np.stack([independent, independent]))
    np.testing.assert_array_equal(x, 1)


def test_fade_edges_and_spectrum():
    a = tone()
    for cfg in (StageConfig("f", "fade", segments=0), StageConfig("f", "fade", ratio=0.00001)):
        y, p = apply(a, cfg)
        np.testing.assert_array_equal(y.samples, a.samples)
        assert p["skip_reason"]
    y, actual = apply(a, StageConfig("f", "fade"))
    assert len(actual["starts"]) == 16 and actual["length"] == 320
    assert y.samples.shape == a.samples.shape
    assert not np.allclose(extract(a, FeatureConfig()).values, extract(y, FeatureConfig()).values)


def test_rir_impulse_tail_mix_and_invalid(tmp_path):
    path = tmp_path / "rir.wav"
    h = np.array([1, 0.5, -0.25], dtype=np.float32)
    sf.write(path, h, 8000, subtype="FLOAT")
    a = AudioBuffer(np.array([[1, 0, 0, 0]], dtype=np.float32), 8000, "impulse")
    cfg = StageConfig("r", "rir", rir_path=str(path), rir_normalize=False)
    y, actual = apply(a, cfg)
    np.testing.assert_allclose(y.samples[0], [1, 0.5, -0.25, 0, 0, 0], atol=1e-7)
    assert actual["rir_sha256"]
    y, _ = apply(a, replace(cfg, wet=0.5, tail="trim"))
    np.testing.assert_allclose(y.samples[0], [1, 0.25, -0.125, 0], atol=1e-7)
    sf.write(path, np.zeros(4), 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="zero-energy"):
        apply(a, cfg)
    sf.write(path, np.ones((4, 3)), 8000, subtype="FLOAT")
    with pytest.raises(ValueError, match="channels"):
        apply(a, cfg)


def test_mask_bounds_fill_replay():
    f = extract(tone(), FeatureConfig(n_mels=20))
    cfg = StageConfig(
        "s",
        "specaugment",
        time_masks=10,
        frequency_masks=10,
        time_width=10000,
        frequency_width=10000,
        fill="constant",
        fill_value=-33,
    )
    y, p = specaugment(f, cfg, np.random.default_rng(4))
    expected = f.values.copy()
    for mask in p["masks"]:
        axis, start, width = mask["axis"], mask["start"], mask["width"]
        assert 0 <= start <= start + width <= f.values.shape[axis]
        selection = [slice(None)] * 3
        selection[axis] = slice(start, start + width)
        expected[tuple(selection)] = -33
    np.testing.assert_array_equal(y.values, expected)
    same, _ = specaugment(
        f, replace(cfg, time_width=0, frequency_width=0), np.random.default_rng(4)
    )
    np.testing.assert_array_equal(same.values, f.values)


def test_pipeline_repeat_order_streams_and_gates():
    a = tone()
    cfg = PipelineConfig(
        stages=(
            StageConfig("n", "noise"),
            StageConfig("f", "fade"),
            StageConfig("s", "specaugment"),
        )
    )
    first = run(a, cfg, retain=True)
    second = run(a, PipelineConfig.from_json(cfg.to_json()))
    np.testing.assert_array_equal(first.features.values, second.features.values)
    assert first.provenance == second.provenance
    other = replace(a, source_id="other")
    run(other, cfg)
    np.testing.assert_array_equal(run(a, cfg).features.values, first.features.values)
    baseline = run(a, cfg, augment=False)
    np.testing.assert_array_equal(baseline.waveform.samples, a.samples)
    assert all(not s["participated"] for s in baseline.provenance["stages"])
    for stage in [
        StageConfig("n", "noise", probability=0),
        StageConfig("n", "noise", enabled=False),
    ]:
        np.testing.assert_array_equal(
            run(a, PipelineConfig(stages=(stage,))).waveform.samples, a.samples
        )
    changed = run(a, cfg, RunContext("tone", variant=2))
    assert not np.array_equal(first.features.values, changed.features.values)
    reordered = run(a, replace(cfg, stages=(cfg.stages[1], cfg.stages[0], cfg.stages[2])))
    assert first.provenance["stages"][1]["actual"] == reordered.provenance["stages"][0]["actual"]
    assert list(first.stages) == ["decoded", "baseline", "n", "f", "features", "s"]
    assert isinstance(first.stages["s"], type(first.features))


def test_all_six_combined_and_reload(tmp_path):
    path = tmp_path / "rir.wav"
    sf.write(path, np.array([1, 0, 0.3], dtype=np.float32), 16000, subtype="FLOAT")
    cfg = PipelineConfig(
        stages=(
            StageConfig("speed", "speed", rates=(0.9, 1.1)),
            StageConfig("stretch", "stretch", rate_range=(0.95, 1.05)),
            StageConfig("noise", "noise"),
            StageConfig("rir", "rir", rir_path=str(path)),
            StageConfig("fade", "fade"),
            StageConfig("mask", "specaugment"),
        )
    )
    a = tone()
    before = a.samples.copy()
    one, two = run(a, cfg), run(a, PipelineConfig.from_json(cfg.to_json()))
    np.testing.assert_array_equal(one.features.values, two.features.values)
    np.testing.assert_array_equal(a.samples, before)
    assert all(s["participated"] for s in one.provenance["stages"])
    assert one.waveform.samples.shape[0] == one.features.values.shape[0] == 2
