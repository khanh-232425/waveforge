# WaveForge Simple v2

WaveForge Simple v2 is a one-screen audio editor for a single recording. Open a file, add processing steps, choose a preset on each card, compare **Gốc** and **Đang chỉnh**, then download a new WAV. It keeps the verified WaveForge v1 processing engine.

## Run

Use Python 3.12, [uv](https://docs.astral.sh/uv/), and FFmpeg/ffprobe for MP3, M4A, MP4, or multi-track containers:

```sh
uv sync --locked
uv run --locked streamlit run app.py
```

Open [localhost:8551](http://localhost:8551). WAV and supported FLAC files can be decoded with SoundFile. The file you open is never overwritten. **Lưu file WAV** downloads the exact float32 WAV bytes used by the **Đang chỉnh** player. Save is unavailable if rendering fails. RIR requires a user-provided WAV/FLAC impulse-response file.

The upload control allows up to 128 MB per file. Simple v2 also limits decoded audio to 32 million samples across all channels (about six minutes of stereo 44.1 kHz audio). A compressed 2–3 MB file can contain much more decoded audio than its disk size suggests. The app reports this limit explicitly if exceeded.

Preprocessing offers trim, channel handling, resampling, and normalization. Waveform effects include speed perturbation, pitch-preserving time stretch, white noise, RIR convolution, and FadeOutIn. SpecAugment changes Log-Mel features only: its card shows actual before/after spectrograms, while the audio player and WAV contain only the preceding waveform processing. Preprocessing follows the core order trim → channels → resample → normalize and must be added before waveform effects. SpecAugment is the final step.

This branch focuses on one-file listening and WAV download. The original research workbench code remains in `src/waveforge/ui.py` for reference; its dataset and tensor export workflow is not exposed in Simple v2. Numerical conventions, limitations, and research references are in [SPEC.md](SPEC.md), [PLAN.md](PLAN.md), and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
