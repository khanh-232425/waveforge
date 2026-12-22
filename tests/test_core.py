import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

from waveforge.audio import AudioBuffer, decode, preprocess
from waveforge.augmentations import fade_envelope, mask_features, waveform
from waveforge.config import (
    RIR,
    Fade,
    Features,
    Noise,
    Output,
    Parameter,
    PipelineConfig,
    Preprocess,
    SpecAugment,
    Speed,
    Stretch,
)
from waveforge.features import extract
from waveforge.pipeline import execute, seed_for


def tone(rate=16000, duration=1, frequency=1000):
    return np.sin(2 * np.pi * frequency * np.arange(round(rate * duration)) / rate).astype(
        np.float32
    )[None, :]


def audio(x=None):
    return AudioBuffer(tone() if x is None else x, 16000)


def rng():
    return np.random.default_rng(123)


def test_waveform_contract():
    for x in (
        np.zeros((1, 0), np.float32),
        np.array([[np.nan]], np.float32),
        np.zeros(10, np.float32),
        np.zeros((1, 4)),
    ):
        with pytest.raises(ValueError):
            audio(x)


def test_config_roundtrip_and_invalid():
    config = PipelineConfig()
    assert PipelineConfig.model_validate_json(config.model_dump_json()) == config
    for update in ({"schema_version": 2}, {"unknown": True}, {"seed": -1}):
        with pytest.raises(ValidationError):
            PipelineConfig.model_validate({**config.model_dump(), **update})
    with pytest.raises(ValidationError):
        Parameter(mode="uniform", minimum=2, maximum=1)
    with pytest.raises(ValidationError):
        Speed(rate=Parameter(value=0))
    with pytest.raises(ValidationError):
        PipelineConfig(stages=tuple(reversed(config.stages)))
    with pytest.raises(ValidationError):
        PipelineConfig(stages=(Features(representation="power"), SpecAugment(enabled=True)))
    with pytest.raises(ValidationError):
        PipelineConfig(
            stages=(Features(), SpecAugment(enabled=True)), output=Output(representation="waveform")
        )


def test_preprocessing_and_preservation():
    x = np.stack((np.arange(1600) / 1600, np.arange(1600) / 800)).astype(np.float32)
    original = x.copy()
    result, meta = preprocess(
        audio(x), Preprocess(trim_start=0.01, trim_end=0.05, channels="mono"), 100000
    )
    np.testing.assert_allclose(result.samples[0], original[:, 160:800].mean(axis=0), atol=1e-7)
    assert result.offset == 0.01
    assert meta["trim_samples"] == [160, 800]
    np.testing.assert_array_equal(x, original)
    normalized, _ = preprocess(audio(x), Preprocess(normalization="rms", target=0.1), 100000)
    assert np.sqrt(np.mean(normalized.samples.astype(float) ** 2)) == pytest.approx(0.1, abs=1e-8)
    np.testing.assert_allclose(normalized.samples[1], normalized.samples[0] * 2)
    silent, meta = preprocess(
        audio(np.zeros((2, 17), np.float32)), Preprocess(normalization="peak"), 1000
    )
    assert not silent.samples.any() and meta["diagnostic"]
    resampled, _ = preprocess(audio(), Preprocess(sample_rate=8000), 100000)
    assert resampled.samples.shape == (1, 8000)
    with pytest.raises(ValueError):
        preprocess(audio(), Preprocess(trim_end=2), 100000)
    with pytest.raises(ValueError):
        preprocess(audio(), Preprocess(channels="select", channel_index=1), 100000)


def test_stft_bin_scaling_coordinates():
    base = dict(n_fft=512, win_length=512, hop=128, center=False)
    magnitude = extract(audio(), Features(representation="magnitude", **base), 1000000, True)
    power = extract(audio(), Features(representation="power", **base), 1000000)
    assert magnitude.values.shape == (1, 257, 122)
    assert np.argmax(magnitude.values[0, :, 10]) == 32
    assert magnitude.frequencies[32] == 1000
    assert magnitude.times[0] == 0.016
    assert magnitude.values[0, 32, 10] == pytest.approx(128, abs=0.001)
    np.testing.assert_allclose(power.values, magnitude.values**2, atol=1e-6)
    assert magnitude.complex_stft.dtype == np.complex64


def test_mel_log_silence_short_and_invalid():
    silence = audio(np.zeros((2, 8), np.float32))
    result = extract(silence, Features(), 100000)
    np.testing.assert_allclose(result.values, -100, atol=1e-5)
    assert result.values.shape[0] == 2
    with pytest.raises(ValueError):
        extract(silence, Features(center=False), 100000)
    assert extract(silence, Features(center=False, pad_short=True), 100000).values.shape[-1] == 1
    with pytest.raises(ValueError):
        extract(audio(), Features(fmax=9000), 100000)
    with pytest.raises(ValueError):
        extract(audio(), Features(n_fft=32, win_length=32, hop=16, n_mels=100), 1000000)
    a = extract(audio(), Features(), 1000000)
    b = extract(audio(tone() * 2), Features(), 1000000)
    significant = a.values > -40
    np.testing.assert_allclose((b.values - a.values)[significant], 20 * np.log10(2), atol=2e-3)


@pytest.mark.parametrize("stage", [Speed(), Stretch()])
def test_rate_identity(stage):
    x = audio()
    result, meta = waveform(x, stage, rng(), 100000)
    np.testing.assert_array_equal(result.samples, x.samples)
    assert meta["rate"] == 1


@pytest.mark.parametrize("cls,frequency", [(Speed, 1250), (Stretch, 1000)])
def test_rate_length_and_pitch(cls, frequency):
    x = audio()
    result, _ = waveform(x, cls(rate=Parameter(value=1.25)), rng(), 100000)
    assert result.samples.shape[-1] == 12800
    spectrum = np.abs(np.fft.rfft(result.samples[0, 2000:-2000]))
    measured = np.fft.rfftfreq(8800, 1 / 16000)[spectrum.argmax()]
    assert abs(measured - frequency) < 4  # finite-window frequency resolution ~1.82 Hz


def test_noise_snr_silence_and_repeat():
    x = audio(np.concatenate((tone(), np.zeros_like(tone())), axis=0))
    result, _ = waveform(x, Noise(level=Parameter(value=20)), rng(), 100000)
    difference = result.samples - x.samples
    measured = 20 * np.log10(
        np.sqrt(np.mean(x.samples[0] ** 2)) / np.sqrt(np.mean(difference[0] ** 2))
    )
    assert measured == pytest.approx(20, abs=1e-4)
    assert not difference[1].any()
    absolute, _ = waveform(x, Noise(mode="dbfs", level=Parameter(value=-30)), rng(), 100000)
    assert np.sqrt(np.mean(absolute.samples[1] ** 2)) == pytest.approx(10 ** (-30 / 20), rel=1e-5)
    again, _ = waveform(x, Noise(level=Parameter(value=20)), rng(), 100000)
    np.testing.assert_array_equal(result.samples, again.samples)


@pytest.mark.parametrize(
    "length,expected", [(4, [1, 0, 0, 1]), (5, [1, 0, 0, 0.5, 1]), (6, [1, 0.5, 0, 0, 0.5, 1])]
)
def test_fade_exact_envelope(length, expected):
    np.testing.assert_array_equal(fade_envelope(length), expected)


def test_fade_repeated_overlap_stereo_and_short():
    x = np.ones((2, 8), np.float32)
    x[1] *= 2
    out, meta = waveform(audio(x), Fade(segments=2, ratio=Parameter(value=1)), rng(), 1000)
    assert meta["starts"] == [0, 0]
    np.testing.assert_array_equal(out.samples[0], fade_envelope(8) ** 2)
    np.testing.assert_array_equal(out.samples[1], out.samples[0] * 2)
    for stage in (Fade(segments=0), Fade(ratio=Parameter(value=0.1))):
        result, details = waveform(audio(x), stage, rng(), 1000)
        np.testing.assert_array_equal(result.samples, x)
        assert details["skip_reason"]
    larger = np.ones((1, 400), np.float32)
    result, details = waveform(audio(larger), Fade(), rng(), 1000)
    expected = larger.copy()
    for start in details["starts"]:
        expected[:, start : start + 8] *= fade_envelope(8)
    np.testing.assert_array_equal(result.samples, expected)


def test_rir_impulse_tail_mix_and_channels(tmp_path):
    path = tmp_path / "rir.wav"
    sf.write(path, [1, 0.5, 0.25], 16000, subtype="FLOAT")
    x = np.zeros((2, 5), np.float32)
    x[:, 0] = [1, 2]
    stage = RIR(path=str(path), normalize=False, wet=Parameter(value=0.5))
    result, meta = waveform(audio(x), stage, rng(), 1000)
    np.testing.assert_allclose(result.samples[0], [1, 0.25, 0.125, 0, 0, 0, 0], atol=1e-7)
    np.testing.assert_allclose(result.samples[1], 2 * result.samples[0], atol=1e-7)
    assert meta["rir"]["content_hash"]
    result, _ = waveform(audio(x), stage.model_copy(update={"tail": "trim"}), rng(), 1000)
    assert result.samples.shape == (2, 5)
    sf.write(path, np.zeros((3, 3)), 16000, subtype="FLOAT")
    with pytest.raises(ValueError):
        waveform(audio(x), stage, rng(), 1000)


def test_specaugment_bounds_fill_and_identity():
    x = np.arange(2 * 8 * 13, dtype=np.float32).reshape(2, 8, 13)
    result, meta = mask_features(
        x, SpecAugment(time_width=999, frequency_width=999, fill="constant", constant=-4), rng()
    )
    expected = x.copy()
    for mask in meta["masks"]:
        axis, start, width = mask["axis"], mask["start"], mask["width"]
        assert 0 <= start <= start + width <= x.shape[axis]
        if axis == 1:
            expected[:, start : start + width] = -4
        else:
            expected[:, :, start : start + width] = -4
    np.testing.assert_array_equal(result, expected)
    identity, _ = mask_features(x, SpecAugment(time_width=0, frequency_width=0), rng())
    np.testing.assert_array_equal(identity, x)
    assert x[0, 0, 0] == 0


def test_pipeline_reproducibility_probability_and_independent_contexts():
    config = PipelineConfig(
        stages=(
            Noise(enabled=True, probability=0),
            Fade(enabled=True),
            Features(),
            SpecAugment(enabled=True),
        )
    )
    result = execute(audio(), config, "source", retain=True)
    again = execute(
        audio(), PipelineConfig.model_validate_json(config.model_dump_json()), "source", retain=True
    )
    np.testing.assert_array_equal(result.features.values, again.features.values)
    assert result.metadata == again.metadata
    assert result.metadata["stages"][0]["status"] == "skipped"
    assert result.metadata["stages"][1]["status"] == "applied"
    np.testing.assert_array_equal(
        result.intermediates["noise"], result.intermediates["preprocessed"]
    )
    baseline = execute(audio(), config, "source", baseline=True)
    np.testing.assert_array_equal(baseline.waveform.samples, tone())
    assert seed_for(1, "a", 0, 0, "noise", "gate") != seed_for(1, "a", 0, 0, "noise", "parameters")
    for mode in ("uniform", "choices"):
        sampled = Parameter(mode=mode, minimum=0.9, maximum=1.1).sample(rng())
        assert 0.9 <= sampled <= 1.1
    renamed = config.model_copy(update={"name": "other"})
    np.testing.assert_array_equal(
        execute(audio(), renamed, "source").features.values, result.features.values
    )


def test_wav_decode_empty_corrupt_resource_guard(tmp_path):
    path = tmp_path / "stereo.wav"
    sf.write(path, np.stack((tone()[0], tone()[0] * 0.5), axis=1), 16000, subtype="FLOAT")
    before = path.read_bytes()
    result, meta = decode(path)
    assert result.samples.shape == (2, 16000) and meta["duration"] == 1
    np.testing.assert_allclose(result.samples[1], result.samples[0] * 0.5)
    assert path.read_bytes() == before
    with pytest.raises(ValueError):
        decode(path, max_samples=100)
    with pytest.raises(ValueError):
        decode(path, track=4)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not a recording")
    with pytest.raises(ValueError):
        decode(bad)
    sf.write(bad, np.zeros(0), 16000)
    with pytest.raises(ValueError):
        decode(bad)


def test_all_six_methods_combined(tmp_path):
    path = tmp_path / "rir.wav"
    sf.write(path, [1, 0.2, 0.1], 16000, subtype="FLOAT")
    config = PipelineConfig(
        stages=(
            Speed(enabled=True, rate=Parameter(mode="uniform", minimum=0.9, maximum=1.1)),
            Stretch(enabled=True, rate=Parameter(value=1.1)),
            Noise(enabled=True),
            RIR(enabled=True, path=str(path)),
            Fade(enabled=True),
            Features(),
            SpecAugment(enabled=True),
        )
    )
    x = np.concatenate((tone(), tone() * 0.5), axis=0)
    untouched = x.copy()
    result = execute(audio(x), config, "combined")
    replay = execute(
        audio(x), PipelineConfig.model_validate_json(config.model_dump_json()), "combined"
    )
    assert result.features.values.shape[0] == 2
    assert np.isfinite(result.features.values).all()
    assert all(stage["status"] == "applied" for stage in result.metadata["stages"])
    np.testing.assert_array_equal(result.features.values, replay.features.values)
    np.testing.assert_array_equal(x, untouched)


def test_transform_resource_guard():
    with pytest.raises(ValueError, match="resource limit"):
        waveform(audio(), Stretch(rate=Parameter(value=0.5), hop=1), rng(), 100000, 10000)


def test_htk_mel_weights_against_analytic_triangles():
    # A bin-centered sinusoid with a rectangular window has positive-frequency
    # power (N/2)^2 at the sinusoid bin; triangle weights follow the HTK formula.
    settings = Features(
        representation="mel",
        n_fft=512,
        win_length=512,
        hop=512,
        window="boxcar",
        center=False,
        n_mels=3,
        mel_scale="htk",
        mel_norm="none",
    )
    result = extract(audio(tone(duration=512 / 16000)), settings, 100000)
    mel_edges = np.linspace(0, 2595 * np.log10(1 + 8000 / 700), 5)
    hz_edges = 700 * (10 ** (mel_edges / 2595) - 1)
    weights = [
        max(
            0,
            min(
                (1000 - hz_edges[i]) / (hz_edges[i + 1] - hz_edges[i]),
                (hz_edges[i + 2] - 1000) / (hz_edges[i + 2] - hz_edges[i + 1]),
            ),
        )
        for i in range(3)
    ]
    np.testing.assert_allclose(
        result.values[0, :, 0], np.array(weights) * 256**2, rtol=2e-6, atol=1e-5
    )
