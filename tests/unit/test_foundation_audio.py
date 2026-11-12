from dataclasses import replace

import numpy as np
import pytest
import soundfile as sf

from waveforge.audio import content_hash, decode, preprocess
from waveforge.config import FeatureConfig, PipelineConfig, PreprocessConfig, StageConfig
from waveforge.contracts import AudioBuffer


def test_config_roundtrip_and_rejection():
    config = PipelineConfig(stages=(StageConfig("speed", "speed", rates=(0.9, 1.1)),))
    assert PipelineConfig.from_json(config.to_json()) == config
    for text in (
        '{"schema_version":2}',
        '{"unknown":1}',
        '{"seed":-1}',
        '{"features":{"n_fft":0}}',
    ):
        with pytest.raises(ValueError):
            PipelineConfig.from_json(text)
    with pytest.raises(ValueError):
        FeatureConfig(win_length=1024)
    with pytest.raises(ValueError):
        PipelineConfig(stages=(StageConfig("s", "specaugment"), StageConfig("n", "noise")))
    with pytest.raises(ValueError):
        PipelineConfig(
            features=FeatureConfig(representation="stft"), stages=(StageConfig("s", "specaugment"),)
        )


@pytest.mark.parametrize(
    "shape,dtype,value",
    [
        ((10,), "float32", 0),
        ((1, 0), "float32", 0),
        ((1, 2), "float64", 0),
        ((1, 2), "float32", np.nan),
    ],
)
def test_invalid_audio(shape, dtype, value):
    with pytest.raises(ValueError):
        AudioBuffer(np.full(shape, value, dtype=dtype), 16000, "source")


@pytest.mark.parametrize("channels", [1, 2])
def test_decode_preserves_source(tmp_path, channels):
    path = tmp_path / "test.wav"
    x = np.tile(np.linspace(-0.8, 0.8, 800, dtype=np.float32), (channels, 1))
    sf.write(path, x.T, 8000, subtype="FLOAT")
    digest = content_hash(path)
    result = decode(path)
    np.testing.assert_array_equal(result.samples, x)
    assert result.sample_rate == 8000 and result.duration == 0.1
    assert result.metadata["decoded_samples"] == 800
    assert content_hash(path) == digest
    with pytest.raises(ValueError):
        decode(path, track=1)
    with pytest.raises(ValueError, match="limit"):
        decode(path, max_bytes=16)


def test_bad_files(tmp_path):
    for name, data in [("empty.wav", b""), ("bad.wav", b"not audio")]:
        path = tmp_path / name
        path.write_bytes(data)
        with pytest.raises(ValueError):
            decode(path)
    with pytest.raises(ValueError):
        decode(tmp_path / "absent.wav")


def test_preprocessing_math_and_immutability():
    x = np.stack([np.arange(100) / 100, np.arange(100) / 200]).astype(np.float32)
    a = AudioBuffer(x.copy(), 100, "test")
    p = preprocess(a, PreprocessConfig(trim_start=0.2, trim_end=0.6, channels="mono"))
    np.testing.assert_allclose(p.samples, (x[0:1, 20:60] + x[1:2, 20:60]) / 2, atol=1e-7)
    assert p.offset_seconds == 0.2
    p = preprocess(a, PreprocessConfig(normalization="rms", target=0.2))
    assert np.sqrt(np.mean(p.samples.astype(float) ** 2)) == pytest.approx(0.2, abs=1e-7)
    np.testing.assert_allclose(p.samples[0], p.samples[1] * 2)
    np.testing.assert_array_equal(a.samples, x)
    assert preprocess(a, PreprocessConfig(sample_rate=77)).samples.shape == (2, 77)
    assert preprocess(a, PreprocessConfig(channels="select", channel_index=1)).samples.shape == (
        1,
        100,
    )
    for cfg in [PreprocessConfig(trim_end=2), PreprocessConfig(channels="select", channel_index=2)]:
        with pytest.raises(ValueError):
            preprocess(a, cfg)
    silent = replace(a, samples=np.zeros_like(x))
    assert np.count_nonzero(preprocess(silent, PreprocessConfig(normalization="peak")).samples) == 0
