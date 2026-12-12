"""WaveForge Simple v2 entry-point and single-file acceptance checks."""

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import streamlit as st
from streamlit.testing.v1 import AppTest

from waveforge.audio import AudioBuffer, decode
from waveforge.simple import SIMPLE_MAX_SAMPLES, available, configuration, render, wav_bytes

APP = Path(__file__).resolve().parents[1] / "app.py"


def fixture_audio() -> AudioBuffer:
    t = np.arange(16000, dtype=np.float32) / 16000
    samples = np.stack(
        (0.25 * np.sin(2 * np.pi * 220 * t), 0.15 * np.sin(2 * np.pi * 440 * t))
    ).astype(np.float32)
    return AudioBuffer(samples, 16000)


def reread(data: bytes) -> np.ndarray:
    values, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    assert rate in (16000, 44100)
    return values.T


def test_entrypoint_empty_and_bad_file(monkeypatch):
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert not app.button

    class Upload:
        name = "broken.wav"

        def getvalue(self):
            return b"not a wav"

    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: Upload())
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert any("Không mở được file" in e.value for e in app.error)
    assert not any(b.label == "Lưu file WAV" for b in app.button)


def test_two_steps_change_remove_and_exact_wav():
    audio = fixture_audio()
    source = "fixed-source"
    first, first_wav = render(
        audio, source, configuration(["speed", "noise"], {"speed": "Nhanh hơn", "noise": "Nhẹ"})
    )
    again, again_wav = render(
        audio, source, configuration(["speed", "noise"], {"speed": "Nhanh hơn", "noise": "Nhẹ"})
    )
    assert first_wav == again_wav
    np.testing.assert_array_equal(first.waveform.samples, reread(first_wav))
    changed, changed_wav = render(
        audio, source, configuration(["speed", "noise"], {"speed": "Chậm hơn", "noise": "Rõ"})
    )
    assert changed_wav != first_wav
    assert changed.waveform.samples.shape[-1] != first.waveform.samples.shape[-1]
    removed, removed_wav = render(audio, source, configuration(["speed"], {"speed": "Chậm hơn"}))
    assert removed_wav != changed_wav
    np.testing.assert_array_equal(removed.waveform.samples, reread(removed_wav))
    np.testing.assert_array_equal(audio.samples, reread(wav_bytes(audio)))


@pytest.mark.parametrize("kind", ["speed", "stretch", "noise", "rir", "fade", "specaugment"])
def test_all_six_methods(kind, tmp_path):
    audio = fixture_audio()
    impulse = tmp_path / "impulse.wav"
    sf.write(impulse, [1.0, 0.5, 0.25], 16000, subtype="FLOAT")
    config = configuration([kind], {}, str(impulse))
    result, data = render(audio, "fixed-source", config)
    np.testing.assert_array_equal(result.waveform.samples, reread(data))
    assert next(p for p in result.metadata["stages"] if p["stage"] == kind)["status"] == "applied"
    if kind == "specaugment":
        assert not np.array_equal(result.intermediates["features"], result.features.values)
        np.testing.assert_array_equal(audio.samples, result.waveform.samples)
    else:
        assert not np.array_equal(audio.samples, result.waveform.samples)


@pytest.mark.parametrize(
    "kind,value",
    [
        ("trim", "5 giây đầu"),
        ("channels", "Gộp mono"),
        ("channels", "Kênh phải"),
        ("rate", "44.1 kHz"),
        ("normalize", "Đỉnh 90%"),
    ],
)
def test_preprocessing(kind, value):
    audio = AudioBuffer(np.tile(fixture_audio().samples, (1, 7)), 16000)
    result, data = render(audio, "fixed-source", configuration([kind], {kind: value}))
    np.testing.assert_array_equal(result.waveform.samples, reread(data))
    if kind == "trim":
        assert result.waveform.samples.shape[-1] == 5 * 16000
    if kind == "channels":
        assert result.waveform.samples.shape[0] == 1
    if kind == "rate":
        assert result.waveform.sample_rate == 44100
    if kind == "normalize":
        assert np.max(np.abs(result.waveform.samples)) == pytest.approx(0.9, abs=1e-6)


def test_order_and_invalid_preset_block_old_result():
    assert "trim" not in available(["speed"])
    assert available(["specaugment"]) == []
    with pytest.raises(ValueError, match="Trim interval"):
        render(fixture_audio(), "fixed-source", configuration(["trim"], {"trim": "5 giây đầu"}))
    with pytest.raises(ValueError, match="user-provided"):
        configuration(["rir"], {})


def test_app_edit_flow_never_keeps_old_current_media(monkeypatch, tmp_path):
    """Exercise the actual app entry point and Streamlit reruns with one uploaded WAV."""
    import streamlit as st

    class Upload:
        name = "tone.wav"

        def getvalue(self):
            return (tmp_path / "tone.wav").read_bytes()

    sf.write(tmp_path / "tone.wav", fixture_audio().samples.T, 16000, subtype="FLOAT")
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: Upload())
    app = AppTest.from_file(str(APP)).run(timeout=30)
    assert not app.exception
    assert len(app.get("audio")) == 2
    current_url = app.get("audio")[1].proto.url
    assert len(app.get("download_button")) == 1

    def press(label):
        next(b for b in app.button if b.label == label).click().run(timeout=30)
        assert not app.exception

    press("＋ Thêm bước")
    press("Đổi tốc độ (đổi cao độ)")
    one_url = app.get("audio")[1].proto.url
    assert one_url != current_url
    press("＋ Thêm bước")
    press("Thêm tiếng ồn trắng")
    two_url = app.get("audio")[1].proto.url
    assert two_url != one_url
    next(r for r in app.radio if r.key == "choice-noise").set_value("Rõ").run(timeout=30)
    assert app.get("audio")[1].proto.url != two_url
    assert len(app.get("download_button")) == 1
    next(b for b in app.button if b.key == "remove-noise").click().run(timeout=30)
    assert len(app.get("audio")) == 2
    assert len(app.get("download_button")) == 1


def test_failed_edit_hides_current_audio_and_save(monkeypatch, tmp_path):
    import streamlit as st

    class Upload:
        name = "short.wav"

        def getvalue(self):
            return (tmp_path / "short.wav").read_bytes()

    sf.write(tmp_path / "short.wav", fixture_audio().samples.T, 16000, subtype="FLOAT")
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: Upload())
    app = AppTest.from_file(str(APP)).run(timeout=30)
    assert len(app.get("audio")) == 2
    app.button[0].click().run(timeout=30)
    next(b for b in app.button if b.label == "Cắt đoạn").click().run(timeout=30)
    next(r for r in app.radio if r.key == "choice-trim").set_value("5 giây đầu").run(timeout=30)
    assert not app.exception
    assert len(app.get("audio")) == 1
    assert not app.get("download_button")
    assert any("Chưa tạo được bản đang chỉnh" in e.value for e in app.error)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for MP3 fixture")
def test_small_three_minute_mp3_opens_in_app(monkeypatch, tmp_path):
    """A 2.7 MB stereo MP3 expands past the v1 eight-million-sample limit."""
    path = tmp_path / "three-minutes.mp3"
    subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=220:sample_rate=44100:duration=180",
            "-filter_complex",
            "pan=stereo|c0=c0|c1=c0",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "128k",
            "-y",
            str(path),
        ],
        check=True,
        timeout=30,
    )
    assert 2_000_000 < path.stat().st_size < 3_000_000
    audio, _ = decode(path, max_samples=SIMPLE_MAX_SAMPLES)
    assert 8_000_000 < audio.samples.size < SIMPLE_MAX_SAMPLES

    class Upload:
        name = path.name

        def getvalue(self):
            return path.read_bytes()

    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: Upload())
    app = AppTest.from_file(str(APP)).run(timeout=60)
    assert not app.exception
    assert not app.error
    assert len(app.get("audio")) == 2
    assert len(app.get("download_button")) == 1
