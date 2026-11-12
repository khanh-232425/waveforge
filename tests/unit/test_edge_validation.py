import json
import subprocess

import numpy as np
import pytest
import soundfile as sf

from waveforge.audio import decoder_command, preprocess
from waveforge.config import FeatureConfig, PipelineConfig, PreprocessConfig, StageConfig
from waveforge.contracts import AudioBuffer
from waveforge.datasets import DatasetRecord
from waveforge.pipeline import run


@pytest.mark.parametrize(
    "raw",
    [
        {"features": {"floor": 0}},
        {"features": {"reference": -1}},
        {"features": {"n_fft": 1.5}},
        {"features": {"center": "yes"}},
        {"stages": [{"id": "f", "kind": "fade", "segments": -1}]},
        {"stages": [{"id": "r", "kind": "speed", "rate": 0}]},
        {"stages": [{"id": "n", "kind": "noise", "probability": 1.1}]},
        {"stages": [{"id": "s", "kind": "speed", "rate_range": [2, 1]}]},
    ],
)
def test_configuration_parameter_boundaries(raw):
    with pytest.raises(ValueError):
        PipelineConfig.from_json(json.dumps(raw))


@pytest.mark.parametrize("track", [1.5, True, "1.5", -1])
def test_track_never_silently_truncates(tmp_path, track):
    path = tmp_path / "source.wav"
    sf.write(path, np.zeros(100), 8000)
    with pytest.raises(ValueError):
        DatasetRecord.from_row({"path": str(path), "track": track}, tmp_path)


def test_decoder_timeout_is_actionable(monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("ffprobe", 30)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(ValueError, match="30s timeout"):
        decoder_command(["ffprobe", "file.mp4"], timeout=30)


def test_peak_preserves_channels_and_reports_no_clipping():
    x = np.array([[0.5, -0.25], [0.25, -0.125]], dtype=np.float32)
    audio = AudioBuffer(x.copy(), 8000, "peak")
    out = preprocess(audio, PreprocessConfig(normalization="peak", target=2))
    np.testing.assert_array_equal(out.samples, x * 4)
    np.testing.assert_array_equal(audio.samples, x)


def test_preview_budget_and_one_sample_fade():
    audio = AudioBuffer(np.ones((1, 1), dtype=np.float32), 8000, "one")
    cfg = PipelineConfig(
        features=FeatureConfig(n_fft=16, win_length=16, n_mels=2),
        stages=(StageConfig("f", "fade"),),
    )
    result = run(audio, cfg)
    np.testing.assert_array_equal(result.waveform.samples, audio.samples)
    assert result.provenance["stages"][0]["actual"]["skip_reason"] == "short_segment"
    audio = AudioBuffer(np.ones((1, 100), dtype=np.float32), 8000, "budget")
    with pytest.raises(ValueError, match="Preview intermediates"):
        run(audio, PipelineConfig(max_array_bytes=600), retain=True)
