# WaveForge

Audio preprocessing, augmentation, and tensor generation for AI research.

WaveForge is a planned interactive application for turning audio recordings into reproducible, training-ready numerical datasets. It will help researchers inspect signal-processing stages, compare augmentation pipelines, and export tensors with the information needed to reproduce them.

**Development status: specification and technical planning. The application is not implemented.** This repository currently contains project documentation; the capabilities below are planned, not available functionality.

## Intended audience

- Speech and audio researchers preparing experiments and machine-learning datasets.
- Students learning how waveform processing affects spectrograms and numerical features.
- Practitioners who need reusable preprocessing pipelines and traceable dataset exports.

The initial target is a local, single-user browser application for workstation datasets containing thousands of recordings. Neural-network training is outside the project scope.

## Planned capabilities

- Import WAV, MP3, FLAC, M4A, and audio tracks from MP4, with additional formats where the installed decoder supports them.
- Inspect metadata and configure resampling, channel handling, trimming, and normalization.
- Generate customizable STFT, Mel, and Log-Mel spectrograms from actual numerical data.
- Combine speed perturbation, time stretching, white noise, room impulse response (RIR), FadeOutIn, and SpecAugment with probabilities and reproducible seeds.
- Compare original, augmented, and intermediate waveforms and spectrograms, including tensor shapes, dtypes, and statistics.
- Build datasets with labels or transcripts, configurable variants, source-safe train/validation/test splits, and bounded-memory processing.
- Export actual `.pt`, `.npy`, and `.npz` tensors with machine-readable metadata and manifests.

FadeOutIn will follow the waveform-domain research method described by [Mengke and Mihajlik (2026)](https://link.springer.com/article/10.1186/s13636-026-00451-8). Its research configuration and reference discrepancies are documented in [SPEC.md](SPEC.md#fadeoutin-research-contract).

## Planned workflow

1. Import recordings and optional labels or transcripts.
2. Inspect metadata and choose preprocessing settings.
3. Configure waveform augmentations, feature extraction, and compatible feature augmentations.
4. Preview stages and compare numerical outputs.
5. Assign source groups to dataset splits and configure augmented variants.
6. Execute the shared pipeline and export tensors, metadata, and processing reports.

## Planned technical setup

The proposed stack is Python 3.12, Streamlit, NumPy, SciPy, librosa, SoundFile, FFmpeg/ffprobe, and Plotly. PyTorch will provide `.pt` export. A UI-independent processing core will serve both interactive previews and a local batch worker.

Dependency management is planned around uv, a project manifest, and a committed lockfile. Automated verification will use pytest, Ruff, and type checking. Compatible package versions and platform support have not yet been tested. Installation and launch instructions will be added after the application scaffold and dependency checks exist.

## Project documentation

| Document | Purpose |
| --- | --- |
| [SPEC.md](SPEC.md) | Product requirements, workflows, acceptance criteria, and edge cases |
| [PLAN.md](PLAN.md) | Technical architecture, numerical contracts, decisions, and open questions |
| [TASKS.md](TASKS.md) | Dependency-ordered development roadmap and completion criteria |
| [AGENTS.md](AGENTS.md) | Persistent development instructions for Codex and contributors |

WaveForge uses lightweight Spec-Driven Development: define behavior in the specification, explain the implementation approach in the architecture plan, and track implementation and validation in the roadmap. The stages build one integrated application.

## License

WaveForge is licensed under the [MIT License](LICENSE). External audio datasets, RIR assets, and reference implementations retain their own licenses.
