# WaveForge

**A guided audio preprocessing and augmentation workbench for reproducible research.**

WaveForge turns audio and video recordings into inspectable numerical tensors.
Researchers can configure a processing pipeline, compare actual waveforms and
spectrograms, and export datasets with source lineage, sampled parameters, and seeds.
A dark, desktop-first interface guides the process across five screens.

This independent implementation is published on **`waveforge_v1`**. It is a local,
single-user application; it does not train neural networks or reproduce paper presets.

## Get started

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and
[FFmpeg/ffprobe](https://ffmpeg.org/download.html), then run:

```sh
git clone --branch waveforge_v1 --single-branch https://github.com/khanh-232425/waveforge.git
cd waveforge
uv python install 3.12
uv sync --locked --no-dev --extra torch
uv run --locked --no-dev --extra torch streamlit run app.py
```

Open [localhost:8551](http://localhost:8551). Keep the terminal running; stop the
server with Ctrl+C. No GPU is required. Omitting `--extra torch` from both commands
provides NumPy-only exports.

**[Complete download, installation, and deployment guide](docs/DEPLOYMENT.md)** —
includes ZIP downloads, macOS/Linux/Windows setup, private remote deployment,
persistent data, updates, sharing, troubleshooting, and developer commands.

## Workflow

| Screen | What you do |
| --- | --- |
| Data selection | Import uploads, folders, or manifests; inspect metadata, audio tracks, and eligibility |
| Pipeline library | Create, import, duplicate, rename, export, and delete reusable JSON pipelines |
| Workspace | Configure ordered stages, enable techniques independently of selection, apply edits, and preview real data |
| Review & run | Review files, settings, seeds, variants, splits, and destination; confirm an immutable run |
| Results | Inspect tensors, plots, intermediates, provenance, progress/errors, and numerical downloads |

Saving augmentation edits changes the draft. Saving the pipeline is a separate
confirmed action. Running a draft does not overwrite a saved pipeline.

## Capabilities

- Decode WAV, MP3, FLAC, M4A, MP4 audio tracks, and other installed-decoder formats.
- Trim, handle channels explicitly, resample, and normalize amplitude.
- Produce STFT magnitude/power, Mel, and Log-Mel features with documented axes and units.
- Apply speed perturbation, pitch-preserving time stretching, white noise, RIR
  convolution, FadeOutIn, and SpecAugment with reproducible random decisions.
- Group sources and exact duplicates before train/validation/test splitting;
  augment training data only by default.
- Export float32 waveform `[C,T]` or feature `[C,F,K]` tensors as `.npy`, `.npz`, or
  `.pt`, alongside configuration, environment, metadata, and dataset manifests.

For a single-file experiment set split fractions to **1 / 0 / 0**. Default
0.8/0.1/0.1 splits require at least three independent groups. RIR files are
user-provided; no asset collection is bundled.

## Repository map

```text
app.py                  Streamlit entrypoint
src/waveforge/          Configuration, decoding, DSP, datasets, jobs, exports, UI
tests/                  Numerical, codec, state, export, visualization, and UI tests
scripts/                Synthetic demo generator and resource benchmark
.streamlit/config.toml  Dark theme and loopback port 8551
pyproject.toml          Runtime, optional export, and development dependencies
uv.lock                 Resolved dependency versions
docs/                   Project overview, deployment, architecture, verification
SPEC.md                 Product contract
PLAN.md                 Original design rationale and links to concrete decisions
TASKS.md                Evidence-based progress and remaining acceptance work
AGENTS.md               Contributor/agent conventions
LICENSE                 MIT license
```

Application data defaults to `.cache/waveforge/`; set `WAVEFORGE_DATA` to use an
external persistent directory. Local environments, uploaded media, and generated
exports are not source files and are excluded from Git. Download the branch ZIP
from GitHub to share a clean project, rather than zipping a used working directory.

## Status and documentation

The prior implementation verification recorded **53 passing tests**, type/lint/format
checks, required-codec fixtures, and a successful five-screen browser workflow on
macOS arm64 with Python 3.12. See [verification details](docs/VERIFICATION.md).
Tests were not rerun during the subsequent documentation and folder cleanup.

Maximum-size previews, actual disk-full/worker-crash recovery, physical audio
playback, additional platforms, and hosted CI remain acceptance work. The app has
explicit resource guards, one worker per job, no durable resume, and no public
multi-user hosting/authentication layer. Untimed transcripts are preserved;
unsupported timestamp transformations and transcript segmentation are rejected.

- [Project description](docs/PROJECT.md)
- [Download and deployment](docs/DEPLOYMENT.md)
- [Architecture and numerical conventions](docs/ARCHITECTURE.md)
- [Product specification](SPEC.md) and [remaining tasks](TASKS.md)

MIT licensed. User-provided recordings and RIRs retain their own licenses.
