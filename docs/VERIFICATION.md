# Verification — independent guided implementation

Recorded 2026-11-16 on macOS 15.5 arm64, Python 3.12.14, 8 logical CPUs, 16 GiB RAM.
These results apply to this worktree and the locked environment, not other WaveForge implementations.

## Prior implementation checks (not rerun during publication cleanup)

| Command | Result |
| --- | --- |
| `.venv/bin/python -m pytest -q` | **53 passed**, no skips, 9.85 seconds on the recorded implementation run |
| `.venv/bin/python -m mypy src/waveforge` | No issues in 13 source files |
| `.venv/bin/ruff check src tests scripts app.py` | All checks passed |
| `.venv/bin/ruff format --check src tests scripts app.py` | All 21 Python files formatted |
| `uv sync --locked --offline --extra torch` | Lockfile resolution and local synchronization succeeded |
| `git diff --check` | Passed |

The test suite emits two expected library warnings in deliberate edge-case tests:
centered constant padding for an eight-sample input with FFT 512, and a deliberately
empty Mel filterbank that WaveForge rejects. Neither test was skipped.

Coverage includes required-codec decoding; malformed, empty, missing, and oversized
inputs; stereo/trim/resampling/normalization; analytic FFT bins/scaling and HTK Mel
triangles; log floors; all six methods individually and combined; FadeOutIn odd/even,
overlap and short-interval behavior; random replay/probability/domain constraints;
pipeline serialization; independent stage/draft/save state; stale confirmation
rejection; large integer seeds; invalid pipeline field blocking; transitive
content/group splits; annotation preservation/rejection; pad/crop/segment lengths;
plain numerical waveform/feature round-trips in all three formats; moved exports;
publication/storage failures; cancellation before and after successful publication;
dead-process status detection; and actual-array plot/statistics adapters.

The full automated five-screen flow imports a generated WAV through folder
validation, configures output and FadeOutIn, saves through confirmation, previews,
confirms a subprocess run, polls completion, loads output, checks exact preview/export
equality, and recomputes source/intermediate comparisons. Save and run cancellation
are separately tested to have no persistence/submission side effects.

Locked runtime versions include NumPy 2.5.4, SciPy 1.18.1, librosa 0.11.0,
SoundFile 0.13.1, soxr 1.1.0, Streamlit 1.67.0, Pydantic 2.14.3, Plotly 6.9.0,
and PyTorch 2.15.0. FFmpeg and ffprobe 9.0.2 were installed system prerequisites.
WAV, FLAC, MP3, M4A, MP4 with a video stream, multiple audio tracks, and a video
without audio were exercised using small generated fixtures.

## Browser verification

The application was launched on `127.0.0.1:8551` from its own environment.
Three clearly labeled synthetic stereo WAVs (220/440/880 Hz, 16 kHz, two seconds)
were generated under ignored `.cache/demo-inputs/`; no private recordings were used.

- Folder validation accepted all three files and enabled Continue.
- The five-screen navigation and three-panel workspace rendered in dark mode.
- Selecting FadeOutIn was separate from enabling it. Save augmentation applied the
  16/0.02/1.0 configuration; Save pipeline opened a confirmation and then became disabled.
- Actual original, preprocessed, processed, and feature comparisons rendered.
  Playback controls were rendered with an explicit playback-only gain.
- Review assigned one source to each requested split and required run confirmation.
- The worker completed three sources with zero failures and four `.npz` tensors:
  three baselines plus one training variant.
- Results displayed a float32 `[2,64,201]` tensor, numerical values/statistics,
  metadata/downloads, and recomputed original/intermediate comparisons.

The original browser run used local ignored data. Generated screenshots and benchmark
output are not part of the source distribution; disposable verification artifacts
were removed during publication cleanup. The measurements and observations are preserved here.
The browser test did not audition audio through physical speakers or test every codec
through the file-picker UI; codec coverage above comes from automated decoder tests.

## Resource experiment

Command: `.venv/bin/python scripts/benchmark.py`.
Each source was a generated ten-second, two-channel, 16 kHz float WAV. The pipeline
used FadeOutIn and Log-Mel, one augmented variant plus a baseline, NumPy archives,
and one worker subprocess. RSS was sampled every 50 ms.

| Sources | Exported items | Peak worker RSS | Elapsed |
| ---: | ---: | ---: | ---: |
| 5 | 10 | 227.56 MiB | 3.81 s |
| 30 | 60 | 240.84 MiB | 13.61 s |

A sixfold source-count increase added about 13.3 MiB peak RSS in this case,
consistent with per-source processing rather than retaining the corpus's tensors.
This is a small measured experiment, not a universal memory or throughput guarantee.
The disposable raw benchmark file was removed during cleanup; measurements are
preserved in this table. Guards and exclusions are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

## Remaining acceptance work

- Complete the broader manual failure-recovery and audio-playback checklist on real
  recordings, including actual worker termination during publication and actual
  filesystem exhaustion (current automated tests inject failures/detect a dead PID).
- Exercise preview retention limits at their maximum and large real corpora; the
  current memory experiment covers batch execution on a small synthetic corpus.
- Add and run hosted CI and validate additional OS/browser environments. No hosted CI
  or cross-platform acceptance result is claimed.

## Publication cleanup

The implementation originated from documentation commit `2cceec1` in an isolated
worktree. Publication uses branch `waveforge_v1`. The source modules and numerical
behavior were not changed during cleanup. The existing 53-test result above is
historical evidence, not a claim that the tests were rerun for this documentation pass.

The cleanup consolidates supporting documents into `docs/`, refreshes the project
introduction, adds a portable installation/deployment guide, and removes disposable
analysis caches. The local environment and application data remain excluded from Git.
Publication checks passed for 9 Markdown files and 36 local links, 21 Python
syntax trees and 59 internal import references, 3 TOML files, compatible Python
constraints, package/lockfile metadata, package layout, and server settings.
Ruff lint and formatting checks passed again using `--no-cache` (21 files).
The staged file inventory and whitespace were also reviewed; numerical tests,
benchmarks, and mypy were not rerun in this cleanup pass.
The original and Argon worktrees, LICENSE, and inherited ignore rules are preserved.
