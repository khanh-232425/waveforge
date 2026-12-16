# WaveForge Simple

WaveForge Simple is a one-screen audio editor for one recording. Open a file, compare **Original** and **Edited** in one player, add an effect, then **Save WAV**. It uses the WaveForge v1 audio engine.

## Run locally

Use Python 3.12, [uv](https://docs.astral.sh/uv/), and FFmpeg/ffprobe for MP3, M4A, MP4, or multi-track containers:

```sh
uv sync --locked
uv run --locked streamlit run app.py
```

Open [localhost:8551](http://localhost:8551). The upload control allows 128 MB per file; decoded audio is limited to 32 million samples across channels (about six minutes of stereo 44.1 kHz audio).

## Use it

- **Open Audio** with WAV, MP3, FLAC, M4A, or MP4. **Change File** starts a new edit. The original file is never modified.
- Use the one player to play, seek, and switch **Original / Edited**. Switching keeps the timestamp and clamps it if the other version is shorter.
- **Add Effect** opens one panel. Pick a technique, choose a preset, and inspect a real Before / After spectrogram example from up to the first 12 seconds of your audio. **Preview** plays the candidate; **Apply Effect** adds it as a chip; **Cancel** leaves the applied chain unchanged. Click a chip to edit it or × to remove it.
- **Save WAV** downloads a new float32 WAV from the exact rendered bytes the Edited player uses. It is disabled during a candidate preview or if the applied render fails.

The available steps are Trim Audio, Choose Channels, Sample Rate, Balance Volume, Change Speed (changes pitch), Stretch Time (preserves pitch), Add White Noise, Room Reverb, Fade Down & Up, and Mask the Spectrogram (SpecAugment). Room presets use deterministic synthetic impulse responses; **My Room File** accepts a user-supplied WAV/FLAC impulse response. The spectrogram examples use the same source clip, frequency coordinates, and color scale within each Before / After pair. SpecAugment fills masks with the feature minimum and outlines the masked time and frequency regions. Its visual preview is shown above the controls; it changes features only, so the WAV remains the preceding waveform.

Preprocessing follows trim → channels → resample → normalize and must be added before waveform effects. SpecAugment is the final step. [SPEC.md](SPEC.md) records the product contract, [PLAN.md](PLAN.md) the design choices, and [TASKS.md](TASKS.md) the verification status. The earlier research workbench remains in `src/waveforge/ui.py` but is not exposed in this interface.
