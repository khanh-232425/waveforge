"""Real codec tests require FFmpeg/ffprobe; no checked-in audio fixtures."""

import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf

from waveforge.audio import decode, probe

pytestmark = pytest.mark.skipif(
    not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="FFmpeg/ffprobe required"
)


def ffmpeg(*args):
    subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", *map(str, args)],
        check=True,
        capture_output=True,
    )


@pytest.mark.parametrize(
    "suffix,codec",
    [("wav", "pcm_s16le"), ("mp3", "libmp3lame"), ("flac", "flac"), ("m4a", "aac"), ("mp4", "aac")],
)
def test_required_codecs(tmp_path, suffix, codec):
    src = tmp_path / "source.wav"
    t = np.arange(16000) / 16000
    x = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(src, np.stack([x, x * 0.5], axis=1), 16000, subtype="FLOAT")
    target = tmp_path / f"encoded.{suffix}"
    ffmpeg("-i", src, "-c:a", codec, target)
    a = decode(target)
    assert a.sample_rate == 16000 and a.samples.shape[0] == 2
    assert abs(a.duration - 1) < 0.1  # Lossy codecs may include encoder padding.
    assert np.isfinite(a.samples).all()
    peak = np.argmax(abs(np.fft.rfft(a.samples[0]))) * a.sample_rate / a.samples.shape[-1]
    assert abs(peak - 440) < 3
    assert a.metadata["decoder_version"]


def test_tracks_and_no_audio(tmp_path):
    path = tmp_path / "tracks.mp4"
    ffmpeg(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=300:duration=0.5",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=900:duration=0.5",
        "-map",
        "0:a",
        "-map",
        "1:a",
        "-c:a",
        "aac",
        path,
    )
    assert len(probe(path)) == 2
    for track, hz in enumerate((300, 900)):
        a = decode(path, track=track)
        peak = np.argmax(abs(np.fft.rfft(a.samples[0]))) * a.sample_rate / a.samples.shape[-1]
        assert abs(peak - hz) < 5
        assert a.metadata["audio_track"] == track
    video = tmp_path / "silent.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=c=black:s=16x16:d=0.1", "-an", video)
    with pytest.raises(ValueError, match="No audio"):
        decode(video)


def test_missing_decoder(tmp_path, monkeypatch):
    path = tmp_path / "audio.m4a"
    ffmpeg("-f", "lavfi", "-i", "sine=duration=0.1", "-c:a", "aac", path)
    monkeypatch.setenv("PATH", "")
    with pytest.raises(ValueError, match="FFmpeg"):
        decode(path)
