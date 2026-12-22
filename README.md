# WaveForge

Prepare reproducible batches of 10-second audio clips for research. Listen to the original and edited signals, compare their Log-Mel spectrograms, and export the same processing chain across a dataset. Audio stays on your machine.

![Original and edited audio with masked Log-Mel features](docs/studio.png)

## Launch

Install Python 3.12 and [uv](https://docs.astral.sh/uv/). Install FFmpeg and ffprobe for additional compressed formats and video audio. From the repository root run

```sh
uv run --locked --no-dev python app.py
```

Open [localhost:8551](http://localhost:8551). Keep the terminal running. The server listens on loopback only. Use trusted local media. Reloading clears the browser's clip list and settings.

For a quick demo, run `uv run --locked --no-dev python scripts/generate_demo.py` once and import the three synthetic stereo clips in `.cache/demo-inputs/`.

## Workflow

1. Drop files or choose **Import audio**. Each file must decode to exactly 10 seconds. The first audio track is used. Limits are 128 MiB and 8 million decoded sample values per input.
2. Select a clip. Add trim, channel handling, resampling or normalization, then waveform effects in your preferred order. Each operation can appear once. Expand a row to edit it or use × to remove it.
3. Choose natural duration or fixed 10 seconds and select **Apply changes**. Selecting another clip also applies the controls. Starting either player pauses the other. SpecAugment changes the plotted features only.
4. **Export batch** writes a new directory under `exports/` in the launch directory. Each successful clip gets its own folder with float32 WAV, JSON settings and, for SpecAugment, NPZ features. Check the summary for failures. Files are processed sequentially and originals are untouched.

[See the fixed-duration batch result](docs/batch.png) · [Numerical behavior](docs/AUDIO.md) · [Development guide](AGENTS.md)

## How it works

The browser sends one file at a time to a local Python server. The editor and batch exporter share a NumPy, SciPy and librosa pipeline. A file fingerprint and seed determine random draws, so previews can be reproduced during export.

- **Timing** · Speed perturbation changes pitch and duration together. Time stretch approximately preserves pitch.
- **Acoustics** · Adjust white noise by SNR, convolve with a synthetic room impulse response, or create randomized FadeOutIn intervals.
- **Features** · SpecAugment masks time frames and Mel bands after any end cropping or silence padding. The NPZ contains the actual masked tensor and physical coordinates.

## Checks

The full test suite uses the optional Torch exporter.

```sh
uv run --locked --extra torch pytest -q
uv run --locked ruff check src tests scripts app.py
uv run --locked ruff format --check src tests scripts app.py
uv run --locked mypy src/waveforge
node --check src/waveforge/web/studio.js
```
