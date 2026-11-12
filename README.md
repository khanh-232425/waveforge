# WaveForge

A local Streamlit application for audio preprocessing, augmentation, inspection, and numerical dataset exports. The processing core is independent of Streamlit, and previews and batch jobs share it.

**Status:** integrated application implemented and tested on macOS arm64 / Python 3.12. Release acceptance is still partial: the full manual visual/playback checklist and hosted Linux CI have not been completed. See [verification evidence](docs/VERIFICATION.md) and [TASKS.md](TASKS.md) for the distinction between implemented and verified work.

## Install and launch

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and FFmpeg/ffprobe. On macOS, `brew install ffmpeg` supplies both decoder executables. On Debian/Ubuntu, use `sudo apt-get install ffmpeg libsndfile1`.

From this repository:

```sh
uv sync --locked --extra torch
uv run --extra torch waveforge
```

Open [WaveForge on localhost](http://127.0.0.1:8501). The launcher binds to `127.0.0.1` and disables Streamlit usage telemetry. Stop the server with Ctrl+C. For a headless session:

```sh
uv run --extra torch waveforge --server.headless true
```

Python is restricted to 3.12 until other versions are validated. The lockfile records exact versions. The `torch` extra enables `.pt` export and the full test suite; Linux resolves CPU-only Torch wheels. `uv sync --locked` without the extra supports NumPy exports and the UI, with a clear error if PyTorch export is requested. No GPU, model weights, training framework, or downloaded audio collection is needed.

Verified locally: Python 3.12.14, NumPy 2.5.4, SciPy 1.18.1, librosa 0.11.0, SoundFile 0.13.1, Streamlit 1.67.0, Plotly 6.9.0, PyTorch 2.15.0, FFmpeg 9.0.2. Windows worker execution is not supported in this implementation; its single-worker lock uses POSIX `flock`. Linux CI is configured but has not been run on the hosted runner.

## Use the application

1. **Import:** upload files or enter a local path. Inspect available audio tracks and choose the zero-based audio-track index. WAV, MP3, FLAC, M4A and MP4 were tested with generated fixtures; codec support still depends on installed decoders. Local directory/manifest import avoids uploading a corpus into browser memory.
2. **Pipeline:** choose preprocessing and STFT/Mel/Log-Mel settings. Add stages using ordered IDs such as `speed,noise,fade,specaugment`, then expand each stage to edit its parameters, probability and enabled flag. For an RIR stage, supply a local RIR path and enable it. Waveform stages must come before SpecAugment. Advanced JSON supports repeated methods with distinct stable IDs. Save/load pipeline JSON to reuse configurations.
3. **Inspector:** click **Process preview**. Inspect decoded original, preprocessed baseline, intermediate stages and final features. Choose an individual stage in **Preview scope** to isolate it. A seed or variant change rerolls explicitly; ordinary inspection does not. Changed settings/source revisions mark visible results stale. Variant 0 is augmentation-free.
4. **Dataset Builder:** validate a directory, CSV/JSONL manifest or uploaded files; check achieved splits; select variants, baselines, tensor outputs, lengths and a new output directory. **Start dataset job** submits an immutable snapshot. Progress refreshes every two seconds while connected. Cancellation takes effect between items. Reattach to an existing job directory after a browser session ends.
5. **Export:** save the current preview as `.npy`, `.npz` or `.pt`, with provenance. Dataset jobs already write their numerical outputs incrementally. Existing output directories are rejected.

Plots use actual processed arrays. Long waveform plots retain bucket minima/maxima; long spectrogram plots display frame means. These reductions do not affect statistics or exported tensors. Playback is PCM16 with a labeled playback-only gain. SpecAugment modifies features; the waveform shown alongside it precedes masking.

## Numerical behavior

- Waveforms are finite `float32 [C,T]`; features are finite `float32 [C,F,K]`, including the channel axis for mono. Complex STFT intermediates are `complex64`.
- Preprocessing order is trim → channels → resample → normalization. Trims use floor-converted, start-inclusive/end-exclusive source samples. Channel downmix is an arithmetic mean. Resampling uses `soxr_hq` with `ceil(T × new_rate / old_rate)` length. Peak/RMS normalization applies one gain across channels; silence is an identity, and peaks are never silently clipped.
- STFT is an unnormalized windowed DFT with explicit periodic window, FFT, hop, centering and padding. Power is squared magnitude. Mel supports Slaney/HTK scales and Slaney/no filter normalization; empty filters are rejected. Log-Mel supports natural log or dB with explicit floor/reference and optional exported dynamic-range clipping. Optional per-example normalization precedes feature masking and output padding.
- Speed perturbation changes pitch and duration. Phase-vocoder time stretching approximately preserves pitch. Both use `round(T/r)` with ties-to-even. White noise supports realized per-channel SNR or absolute RMS dBFS. RIR convolution supports mono broadcast/channel matching, optional unit energy, wet/dry mix, full tails or explicit trimming.
- FadeOutIn uses the agreed research configuration: **16 segments / 0.02 ratio / probability 1.0**, linear ramps to zero, shared channels, overlap multiplication. The reference constructor instead uses 4 / 0.03. Segments shorter than four samples are skipped with a diagnostic. This independent implementation follows [SPEC.md](SPEC.md#fadeoutin-research-contract); no ASR improvement or bitwise reference-equivalence claim is made.
- SpecAugment samples bounded time/frequency mask widths and starts on Mel/Log-Mel. Zero, minimum or constant fills are recorded in feature units; zero dB is not silence.

Seeds use versioned SHA-256 contexts and isolated PCG64 streams. Provenance records root/derived seeds, gates, rates, fades, masks, RIR hashes, decoder versions and configuration identity. Exact replay is tested in the locked local environment; cross-platform FFT/decoder/resampler equality is not promised.

## Dataset manifests and lengths

JSONL records require `path` and accept `source_id`, `group_id`, `label`, `transcript`, `split` and `track`:

```json
{"path":"audio/example.wav","source_id":"utterance-001","group_id":"speaker-01","label":{"language":"en"},"transcript":"hello","split":"train","track":0}
```

Paths resolve relative to the manifest. CSV uses the same columns and stores labels as strings. IDs must be unique. Conflicting labels/transcripts on identical content are rejected. Default IDs are hashes of resolved paths; supply explicit IDs for identities stable across source-folder moves. For preview/batch parity, enter the manifest's source ID in Import and use the same track, seed and variant. Segment preview parity is available through the Python `RunContext` API and is tested.

Content duplicates and supplied groups are joined transitively before splitting. Supplied splits are preserved; conflicting assignments fail. Automatic ratios are approximate at group boundaries and achieved counts are shown. Tiny datasets must explicitly disable unused splits (for example, `1 / 0 / 0`). Default augmentation is training-only, with one variant plus the baseline. Probability gates may yield identical variants.

Variable lengths are the default. Padding never truncates; cropping must be explicit. Fixed length is measured in waveform samples or feature frames; choose a single output representation for fixed length. Segmentation uses preprocessed waveform samples before augmentation, retains the short final segment, and records offsets/lineage. Valid intervals `[0, valid_length)` identify padding without allocating a full mask. Crops/segments/trims that would mislabel an untimed transcript are rejected. Timestamped annotations are unsupported and rejected; no alignments are invented.

## Read exported tensors

Each run includes `config.json`, `environment.json`, `manifest.jsonl`, `report.json`, and split directories. Dataset runs also include an immutable `job.json`, `status.json`, progress events and errors when present. Artifact paths in manifests are relative and remain usable after moving the export directory. Local job snapshots retain absolute source/RIR paths for execution; they are not a portable copy of source assets.

```python
import json
from pathlib import Path

import numpy as np

root = Path("/path/to/export")
row = json.loads((root / "manifest.jsonl").read_text().splitlines()[0])
artifact = next(iter(row["artifacts"].values()))
path = root / artifact["path"]

if artifact["format"] == "npy":
    # One plain array per file; both-output runs have two artifact entries.
    arrays = {artifact["members"][0]: np.load(path, allow_pickle=False)}
elif artifact["format"] == "npz":
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
else:
    import torch

    tensors = torch.load(path, weights_only=True, map_location="cpu")
    arrays = (
        {name: tensor.numpy() for name, tensor in tensors.items()}
        if isinstance(tensors, dict)
        else {artifact["members"][0]: tensors.numpy()}
    )
print({name: (array.shape, array.dtype) for name, array in arrays.items()})
```

The loader selects the branch using the artifact's `format`. Arrays never contain pickled metadata or WaveForge-specific classes. Metadata describes axis order, lengths, coordinates, source identity, labels, splits, settings and actual augmentation outcomes. A success row is appended only after every referenced tensor is atomically published. Interrupted writes can leave unreferenced artifacts, which are not counted as successful samples. Resume is not implemented; use a fresh directory for another run.

## Checks and example

```sh
uv run --extra torch pytest -ra
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run python examples/synthetic_workflow.py /tmp/waveforge-demo
uv run python examples/benchmark.py --count 100 --seconds 2
```

The example destination must be new. It creates three synthetic stereo tones, labeled records, safe splits, augmentations and independently reloadable exports. No generated recordings or exports are committed.

Default guards are 256 MiB per principal array / retained preview and 1 GiB per encoded dataset file. These are configurable guards, **not a total-process RSS ceiling**. A worker retains the active recording and its current transforms; metadata indexes scale with source count. Whole recordings are decoded before segmentation, so oversized recordings must be externally shortened or processed with a deliberately raised limit. Benchmarks on Apple M2/macOS 15.5 used 2-second stereo/16 kHz sources, one variant plus baseline, waveform + feature NPZ outputs: 10 sources used 189.6 MiB peak RSS / 3.00 s; 100 used 190.9 MiB / 9.52 s. These measurements do not establish performance for thousands of long recordings.

## Project documents and license

[SPEC.md](SPEC.md) is the product contract; [PLAN.md](PLAN.md) explains architecture and conventions; [TASKS.md](TASKS.md) records verified progress; [AGENTS.md](AGENTS.md) contains development instructions. [Verification evidence](docs/VERIFICATION.md) records tests, tolerances and remaining acceptance work.

[MIT License](LICENSE). User-provided RIR/audio assets retain their own licenses. No external research implementation or audio asset is bundled. Training and paper-preset reproduction are outside scope.
