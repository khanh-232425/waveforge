import numpy as np
import pytest
import soundfile as sf

from waveforge.audio import AudioBuffer
from waveforge.media import wav_bytes
from waveforge.studio import preview, read_clip, render, save


@pytest.fixture
def clip():
    return AudioBuffer(np.random.default_rng(1).normal(0, 0.1, (2, 160000)).astype("f"), 16000)


def test_strict(tmp_path, clip):
    path = tmp_path / "a.wav"
    for delta in (-1, 0, 1):
        sf.write(path, np.zeros(160000 + delta), 16000)
        if delta:
            with pytest.raises(ValueError, match="Expected 10"):
                read_clip(path)
        else:
            assert read_clip(path).samples.shape == (1, 160000)


@pytest.mark.parametrize("rate", [0.9, 1.1])
def test_duration(clip, rate):
    chain = {"speed": {"rate": rate}}
    natural = render(clip, "a", chain).waveform.samples
    assert natural.shape == (2, round(160000 / rate))
    fixed = render(clip, "a", chain, True)
    assert fixed.waveform.samples.shape == clip.samples.shape
    np.testing.assert_array_equal(
        fixed.waveform.samples,
        np.pad(natural[:, :160000], ((0, 0), (0, max(0, 160000 - natural.shape[1])))),
    )
    assert fixed.features.times[-1] == 10


def test_export(tmp_path, clip):
    chain = {"noise": {"level": 20}}
    base = render(clip, "a", chain)
    chain["spec"] = {"time_width": 50, "frequency_width": 20}
    edited = render(clip, "a", chain)
    assert (
        preview(base)["wav"] == preview(edited)["wav"] != preview(render(clip, "b", chain))["wav"]
    )
    assert not np.array_equal(base.features.values, edited.features.values)
    save(tmp_path, "a.wav", render(clip, "a", chain), dict(chain=chain))
    assert (tmp_path / "a-edited.wav").read_bytes() == wav_bytes(edited.waveform)
    with np.load(tmp_path / "a-edited.npz") as archive:
        np.testing.assert_array_equal(archive["logmel"], edited.features.values)
    with pytest.raises(FileExistsError):
        save(tmp_path, "a.wav", edited, dict(chain=chain))


def test_invalid(clip):
    with pytest.raises(ValueError):
        render(clip, "a", {"trim": {"trim_start": 5, "trim_end": 1}})
    with pytest.raises(ValueError):
        render(clip, "a", {"speed": {"rate": 0}})
