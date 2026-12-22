"""Codec acceptance requires installed ffmpeg/ffprobe; no silent skips."""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from waveforge.audio import decode


@pytest.mark.parametrize(
    "extension,codec",
    [("wav", "pcm_s16le"), ("flac", "flac"), ("mp3", "libmp3lame"), ("m4a", "aac"), ("mp4", "aac")],
)
def test_required_formats(tmp_path, extension, codec):
    assert shutil.which("ffmpeg") and shutil.which("ffprobe"), (
        "Provision FFmpeg for codec acceptance"
    )
    source = tmp_path / "source.wav"
    samples = np.sin(2 * np.pi * 440 * np.arange(8000) / 16000) * 0.2
    sf.write(source, np.stack((samples, samples * 0.5), axis=1), 16000)
    target = tmp_path / f"encoded.{extension}"
    command = ["ffmpeg", "-v", "error", "-i", str(source)]
    if extension == "mp4":
        command += [
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=16x16:r=10:d=0.5",
            "-c:v",
            "mpeg4",
            "-shortest",
        ]
    subprocess.run([*command, "-c:a", codec, str(target)], check=True, capture_output=True)
    audio, meta = decode(target)
    assert audio.sample_rate == 16000 and audio.samples.shape[0] == 2
    assert 0.45 <= meta["duration"] <= 0.6
    spectrum = np.abs(np.fft.rfft(audio.samples[0]))
    peak = np.fft.rfftfreq(audio.samples.shape[-1], 1 / 16000)[spectrum.argmax()]
    assert abs(peak - 440) < 5


def test_multiple_tracks_and_no_audio(tmp_path):
    target = tmp_path / "tracks.mkv"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.3",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=880:duration=0.3",
            "-map",
            "0:a",
            "-map",
            "1:a",
            "-c:a",
            "pcm_f32le",
            str(target),
        ],
        check=True,
    )
    a, _ = decode(target, 0)
    b, meta = decode(target, 1)
    assert meta["track"] == 1 and not np.array_equal(a.samples, b.samples)
    video = tmp_path / "silent.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=16x16:d=0.1",
            "-an",
            "-c:v",
            "mpeg4",
            str(video),
        ],
        check=True,
    )
    with pytest.raises(ValueError, match="no audio"):
        decode(video)


def test_missing_decoder_has_actionable_error(tmp_path, monkeypatch):
    path = tmp_path / "broken.mp3"
    path.write_bytes(b"invalid")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(ValueError, match="FFmpeg/ffprobe"):
        decode(path)
