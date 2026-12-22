"""Single-screen UI acceptance and numerical handoff checks."""

import io
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import streamlit as st
from streamlit.testing.v1 import AppTest

from legacy.simple import (
    SIMPLE_MAX_SAMPLES,
    TITLES,
    Step,
    available,
    configuration,
    example_figure,
    render,
    wav_bytes,
)
from legacy.simple_player import player_html
from waveforge.audio import AudioBuffer, decode

APP = Path(__file__).resolve().parent / "legacy_editor.py"


def fixture_audio(seconds=1, channels=2) -> AudioBuffer:
    t = np.arange(16000 * seconds, dtype=np.float32) / 16000
    left = 0.25 * np.sin(2 * np.pi * 220 * t)
    right = 0.15 * np.sin(2 * np.pi * 440 * t)
    return AudioBuffer(np.stack((left, right)[:channels]).astype(np.float32), 16000)


def read_wav(data: bytes) -> np.ndarray:
    values, _ = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return values.T


def open_app(monkeypatch, path):
    class Upload:
        name = path.name

        def getvalue(self):
            return path.read_bytes()

    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: Upload())
    app = AppTest.from_file(str(APP)).run(timeout=60)
    assert not app.exception
    return app


def press(app, label):
    next(button for button in app.button if button.label == label).click().run(timeout=60)
    assert not app.exception


def test_entrypoint_empty_and_invalid_file(monkeypatch):
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert not app.get("download_button")

    class BadUpload:
        name = "broken.wav"

        def getvalue(self):
            return b"not audio"

    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: BadUpload())
    app = AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert any("Could not open this file" in error.value for error in app.error)
    assert not app.get("download_button")


def test_two_steps_change_remove_and_exact_wav():
    audio = fixture_audio()
    first, first_wav = render(
        audio,
        "source",
        configuration(
            [Step("speed", "Slightly Faster"), Step("noise", "Light Hiss")], audio.sample_rate
        ),
    )
    again, again_wav = render(
        audio,
        "source",
        configuration(
            [Step("speed", "Slightly Faster"), Step("noise", "Light Hiss")], audio.sample_rate
        ),
    )
    assert first_wav == again_wav
    assert b"PEAK" not in first_wav
    np.testing.assert_array_equal(first.waveform.samples, read_wav(first_wav))
    changed, changed_wav = render(
        audio,
        "source",
        configuration(
            [Step("speed", "Much Slower"), Step("noise", "Noticeable Hiss")], audio.sample_rate
        ),
    )
    assert changed_wav != first_wav
    assert changed.waveform.samples.shape[-1] != first.waveform.samples.shape[-1]
    removed, removed_wav = render(
        audio, "source", configuration([Step("speed", "Much Slower")], audio.sample_rate)
    )
    assert removed_wav != changed_wav
    np.testing.assert_array_equal(removed.waveform.samples, read_wav(removed_wav))
    np.testing.assert_array_equal(audio.samples, read_wav(wav_bytes(audio)))


@pytest.mark.parametrize(
    "kind,preset",
    [
        ("speed", "Much Slower"),
        ("stretch", "Slightly Faster"),
        ("noise", "Noticeable Hiss"),
        ("rir", "Small Room"),
        ("fade", "Many Dips"),
        ("specaugment", "Medium"),
    ],
)
def test_all_six_methods(kind, preset):
    audio = fixture_audio()
    result, data = render(audio, "source", configuration([Step(kind, preset)], audio.sample_rate))
    np.testing.assert_array_equal(result.waveform.samples, read_wav(data))
    assert next(p for p in result.metadata["stages"] if p["stage"] == kind)["status"] == "applied"
    if kind == "specaugment":
        assert not np.array_equal(result.intermediates["features"], result.features.values)
        np.testing.assert_array_equal(audio.samples, result.waveform.samples)
        stage = next(p for p in result.metadata["stages"] if p["stage"] == kind)
        assert stage["actual"]["fill"] == float(result.intermediates["features"].min())
    else:
        assert not np.array_equal(audio.samples, result.waveform.samples)


@pytest.mark.parametrize(
    "step",
    [
        Step("trim", "Selected Part", end=1.0),
        Step("channels", "Mix to Mono"),
        Step("channels", "Right Only"),
        Step("rate", "44.1 kHz"),
        Step("normalize", "Even Out Peaks"),
    ],
)
def test_preprocessing(step):
    audio = fixture_audio(seconds=2)
    result, data = render(audio, "source", configuration([step], audio.sample_rate))
    np.testing.assert_array_equal(result.waveform.samples, read_wav(data))
    if step.kind == "trim":
        assert result.waveform.samples.shape[-1] == 16000
    if step.kind == "channels":
        assert result.waveform.samples.shape[0] == 1
    if step.kind == "rate":
        assert result.waveform.sample_rate == 44100
    if step.kind == "normalize":
        assert np.max(np.abs(result.waveform.samples)) == pytest.approx(0.9, abs=1e-6)


def test_order_bad_trim_and_room_file():
    assert "trim" not in available([Step("speed", "Slightly Slower")])
    assert available([Step("specaugment", "Medium")]) == []
    with pytest.raises(ValueError, match="Trim interval"):
        render(
            fixture_audio(), "source", configuration([Step("trim", "Selected Part", end=5)], 16000)
        )
    with pytest.raises(ValueError, match="user-provided"):
        configuration([Step("rir", "My Room File")], 16000)


def test_example_uses_common_scales_and_real_masks():
    audio = fixture_audio(seconds=3)
    figure, note = example_figure(audio, "source", [], "specaugment")
    assert "masked time strips" in note
    assert len(figure.data) == 2
    assert figure.data[0].coloraxis == figure.data[1].coloraxis
    assert figure.layout.coloraxis.cmin < figure.layout.coloraxis.cmax
    assert len(figure.layout.shapes) > 0
    assert not np.array_equal(figure.data[0].z, figure.data[1].z)
    speed, _ = example_figure(audio, "source", [], "speed")
    assert max(speed.data[1].x) > max(speed.data[0].x)


@pytest.mark.parametrize("kind", list(TITLES))
def test_every_technique_has_a_real_paired_example(kind):
    figure, note = example_figure(fixture_audio(seconds=6), "source", [], kind)
    assert len(figure.data) == 2
    assert figure.data[0].coloraxis == figure.data[1].coloraxis
    assert len(figure.data[0].x) and len(figure.data[1].x)
    assert len(figure.data[0].y) and len(figure.data[1].y)
    np.testing.assert_allclose(figure.data[0].y, figure.data[1].y)
    assert note


def test_player_has_one_control_and_clamped_switch():
    html = player_html("/media/original.wav", "/media/edited.wav", "song.wav")
    assert html.count('<audio id="audio"') == 1
    assert html.count('id="play"') == 1
    assert html.count('id="progress"') == 1
    assert "Math.min(position,Math.max(0" in html
    assert "aria-pressed" in html and "focus-visible" in html
    assert "prefers-reduced-motion" in html
    assert 'id="edited"' in player_html("a", None, "song.wav")
    assert "edited.disabled=!tracks.edited" in player_html("a", None, "song.wav")


def test_app_preview_cancel_apply_edit_remove(monkeypatch, tmp_path):
    path = tmp_path / "tone.wav"
    sf.write(path, fixture_audio().samples.T, 16000, subtype="FLOAT")
    app = open_app(monkeypatch, path)
    assert len(app.get("iframe")) == 1
    assert len(app.get("download_button")) == 1
    original_bytes = app.session_state.simple_applied_wav
    press(app, "＋ Add Effect")
    press(app, "✦  Change Speed")
    assert len(app.get("download_button")) == 1
    press(app, "▶ Preview")
    assert app.session_state.simple_steps == []
    assert app.session_state.simple_preview_wav != original_bytes
    assert not app.get("download_button")
    assert next(b for b in app.button if b.label == "⬇ Save WAV").disabled
    next(r for r in app.radio if r.key == "draft-speed").set_value("Much Faster").run(timeout=60)
    assert app.session_state.simple_preview_key is None
    assert len(app.get("download_button")) == 1
    press(app, "Cancel")
    assert app.session_state.simple_steps == []
    assert app.session_state.simple_applied_wav == original_bytes
    assert len(app.get("download_button")) == 1

    press(app, "＋ Add Effect")
    press(app, "✦  Change Speed")
    press(app, "▶ Preview")
    candidate = app.session_state.simple_preview_wav
    press(app, "Apply Effect")
    assert app.session_state.simple_applied_wav == candidate
    press(app, "＋ Add Effect")
    press(app, "✦  Add White Noise")
    press(app, "Apply Effect")
    assert len(app.session_state.simple_steps) == 2
    assert len(app.get("download_button")) == 1
    second = app.session_state.simple_applied_wav
    next(b for b in app.button if b.key == "edit-1").click().run(timeout=60)
    next(r for r in app.radio if r.key == "draft-noise").set_value("Noticeable Hiss").run(
        timeout=60
    )
    assert app.session_state.simple_steps[1].preset == "Light Hiss"
    press(app, "Apply Effect")
    assert app.session_state.simple_applied_wav != second
    next(b for b in app.button if b.key == "remove-1").click().run(timeout=60)
    assert len(app.session_state.simple_steps) == 1
    assert len(app.get("download_button")) == 1
    np.testing.assert_array_equal(
        read_wav(app.session_state.simple_applied_wav),
        render(
            fixture_audio(),
            app.session_state.simple_source,
            configuration(app.session_state.simple_steps, 16000),
        )[0].waveform.samples,
    )


def test_error_and_specaugment_visual_only(monkeypatch, tmp_path):
    path = tmp_path / "short.wav"
    sf.write(path, fixture_audio().samples.T, 16000, subtype="FLOAT")
    app = open_app(monkeypatch, path)
    press(app, "＋ Add Effect")
    press(app, "✦  Mask the Spectrogram")
    assert next(b for b in app.button if b.label == "Visual Preview Above").disabled
    press(app, "Apply Effect")
    assert app.session_state.simple_applied_wav == app.session_state.simple_original_wav
    assert len(app.get("download_button")) == 1
    # Force a bad applied edit and verify that the old Edited bytes are cleared.
    app.session_state.simple_steps = [Step("trim", "Selected Part", end=5)]
    app.session_state.simple_applied_key = None
    app.run(timeout=30)
    assert not app.exception
    assert app.session_state.simple_applied_wav is None
    assert not app.get("download_button")
    assert any("Edited audio is unavailable" in e.value for e in app.error)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg is required for MP3 fixture")
def test_small_three_minute_mp3_opens_in_app(monkeypatch, tmp_path):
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
    app = open_app(monkeypatch, path)
    assert not app.error
    assert len(app.get("iframe")) == 1
    assert len(app.get("download_button")) == 1
