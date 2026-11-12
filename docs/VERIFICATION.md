# Verification record

Date: 2026-11-12. Host: Apple M2, macOS 15.5 arm64, Python 3.12.14. Exact Python packages are recorded in `uv.lock`; FFmpeg/ffprobe 9.0.2 were explicitly provisioned. No private recordings or external RIR collections were used.

## Final command results

- Development environment: **73 tests passed, 0 skipped**, 8 expected warnings (20.28 seconds).
- Separate rebuilt non-editable locked installation: **73 tests passed, 0 skipped**, 8 expected warnings (23.91 seconds).
- Ruff check: passed. Ruff format check: 37 files already formatted. mypy: no issues in 19 source files. `git diff --check`: passed.
- `python -I` installed-core import succeeded without importing Streamlit. The README loader ran against the synthetic export and returned waveform `[2,16000]` and features `[2,40,101]`, both float32.

## Verified automated behavior

Tests are generated from silence, tones, impulses, ramps and stereo fixtures. Core tests do not require Streamlit imports. The final command results are summarized in TASKS.md; the clean installation check uses a separate virtual environment and a non-editable built package, not the development import path.

| Area | Evidence |
| --- | --- |
| Ingestion | WAV/MP3/FLAC/M4A/MP4 encode/decode fixtures; selected tracks in a two-track MP4; no-audio video; missing decoder; corrupt/empty/missing source; original-file hashes; size guards; decoder timeout conversion |
| Preprocessing | Floor trim intervals, mono arithmetic mean, channel selection, resampling length, shared-channel peak/RMS gain, silence identity, no clipping, unchanged input arrays |
| Features | Independent complex sinusoid DFT value, known frequency bin, impulse flat spectrum, magnitude/power identity, centered and noncentered frame coordinates, Mel filter area/support, dB ratios, natural logs, floors, normalization and invalid/short signals |
| Augmentations | Rate-one exact identity, pitch/duration distinction, measured per-channel noise RMS/SNR, RIR impulse/tail/wet-dry mix and invalid RIRs, exact even/odd fade ramps and repeated/overlapping intervals, mask reconstruction from recorded bounds/fills, all six in one pipeline |
| RNG/order | JSON config reload, same source/context repeat, reordered source calls, independent stable stage streams, probability 0/1, disabled/baseline skips, explicit reroll, forbidden waveform-after-feature order |
| Datasets | Directory/CSV/JSONL paths and annotations, duplicate/conflicting IDs, content/group transitive leakage components, supplied split conflicts, nonempty-split feasibility, variants/training-only counts, source changes, offsets and final short segments, padding/crop metadata, transcript rejection |
| Worker | Real subprocess completion, duplicate submission rejection, immutable job settings under UI edits, source/item counters, cancellation before start and between items, actual SIGTERM interruption and PID-liveness detection, principal-array guards, previous derived tensor lifetime |
| Exports | Exact independently loaded `.npy`/`.npz`/safe `.pt` values for selected/both outputs; external `python -I` safe Torch load; relocated directories; no overwrite; simulated disk-full partial serialization and permission failure; missing optional Torch capability; no false-success manifest rows |
| Parity | Full-file and preprocessed-segment preview/batch parity, baseline and augmented variants, labels/transcripts and feature coordinates in metadata |
| UI/adapters | Four Streamlit AppTests: startup/validation, actual preview + stage selection + stale state + preview export, dataset submission/polling/immutable config, cancellation/error monitor. Plot-data min/max and aggregation tests; full-array statistics; playback-only gain leaves arrays unchanged |

Tests deliberately provoke librosa warnings for FFTs longer than a centered short input and an empty Mel bank. These are expected diagnostic paths: centered padding is explicit, and empty filters are rejected. They are not skipped or treated as evidence of unsupported codecs working.

## Numerical tolerances

- Saved tensors and same-environment replay/parity: exact array equality, including dtype/shape. Fade envelopes/overlap checks use exact small float32 values.
- Unnormalized 256-point DFT coefficient: absolute tolerance `1e-5`, accounting for float32 input/FFT rounding. Magnitude-power and impulse spectrum checks: `1e-6`; convolution impulse mixtures: `1e-7`.
- Noise SNR: `1e-5` dB; absolute noise RMS and waveform normalization: `1e-7`. Feature normalization mean/std: `2e-6`.
- Tone pitch: within 4 Hz for speed/stretch (larger than the FFT-bin resolution of the inspected interior interval), and 3–5 Hz for codec fixtures. Lossy codec duration allows encoder padding up to 0.1 s; this does not assert sample-exact lossy decoding.
- Slaney filter area numerical integration: absolute error below 0.015 at FFT 1024 / 16 kHz / 20 bands. This is a sampled triangular-filter check, not an asserted continuous integral for arbitrary settings.
- Log identities: `1e-6`; displayed frame-mean comparison: `2e-5` for float32 reduction. Source arrays must remain exactly unchanged.

No cross-platform bitwise guarantee, ASR-quality improvement, or bitwise research-reference equivalence is claimed.

## End-to-end and installation checks

The following were executed locally:

```sh
uv sync --locked --extra torch
uv run --extra torch pytest -ra
uv run ruff check .
uv run ruff format --check .
uv run mypy src
uv run python examples/synthetic_workflow.py /tmp/waveforge-verified-demo
```

Actual provisioning used the temporary uv executable `/tmp/waveforge-bootstrap/bin/uv` (0.13.7) and an explicitly located Python 3.12.14 interpreter. The project `.venv` tools ran the listed pytest/Ruff/mypy checks directly. The equivalent README commands use `uv` from PATH. A second installation used `UV_PROJECT_ENVIRONMENT=/tmp/waveforge-clean-env`, `uv sync --locked --offline --extra torch --no-editable`, and the shared cached wheels. Offline here means no downloads were needed; a new user's first installation requires network access.

The synthetic example generated three one-second stereo sources with labels and three independent groups. The run exported four items (three baselines, one training augmentation), with train/validation/test source counts 1/1/1. Every numerical archive was reloaded and checked for finite channel-preserving tensors.

The `waveforge` launcher and core importability were checked. The real Streamlit server started on `127.0.0.1:8501`; the browser rendered WaveForge and processed the synthetic tone. The local launch required sandbox permission to bind its localhost socket; this is a Codex execution restriction, not an application dependency.

## Resource evidence

Two fresh benchmark processes ran `examples/benchmark.py`, with warm installed-package/JIT caches. Every source was two seconds, stereo, 16 kHz float32; each generated a baseline and one noise+FadeOutIn variant, with 40-bin Log-Mel and waveform NPZ outputs. Timing includes worker execution, decoding, transforms and publication, but excludes fixture generation and initial top-level imports. Peak RSS covers process lifetime.

| Sources | Exported items | Peak RSS | Elapsed worker time |
| --- | --- | --- | --- |
| 10 | 20 | 189.61 MiB | 3.00 s |
| 100 | 200 | 190.94 MiB | 9.52 s |

Raw results: [10 sources](benchmark-10.json), [100 sources](benchmark-100.json). A 10× corpus increase raised peak RSS by about 1.33 MiB. A separate weak-reference writer test confirms previous derived arrays are released; the current source segment is intentionally retained across its variants. This supports bounded tensor retention for the tested corpus, not an absolute workstation capacity claim. Thousands of long recordings and remote filesystems remain unbenchmarked.

Default guards are 256 MiB per principal tensor/retained preview and 1 GiB per encoded input file. They are not total RSS limits. Whole-recording decode, STFT/vocoder/convolution workspaces, imports and metadata indexing consume additional memory. Inputs exceeding the guards fail explicitly; segmentation does not bypass whole-recording decoding.

## Manual browser and playback checklist

This checklist distinguishes observed browser behavior from automated AppTest evidence.

- [x] Localhost startup and real browser rendering of Import/Pipeline/Inspector controls.
- [x] Load generated stereo tone via local path and process FadeOutIn + SpecAugment.
- [x] Observe actual decoded shape `[2,16000]`, float32, finite values, RMS and duration in Inspector.
- [x] Observe intermediate stage choices (`decoded`, `baseline`, `fade`, `features`, `specaugment`).
- [x] Enable comparison panels and observe decoded/baseline/final plot containers and physical-unit labels in browser state.
- [ ] Complete visual inspection of every individual augmentation, duration-changing axes and all comparison plot layouts at useful zoom levels.
- [ ] Listen to original/transformed playback, including peaks above full scale, and assess perceived playback behavior. Generated playback bytes/gain isolation are automated-test verified; listening is not.
- [ ] Manually exercise all browser codec/output/cancellation/interruption errors. Automated core/AppTests cover these mechanisms, including simulated full/read-only destinations; the physical disk was not filled.

The browser verification tab became unavailable before the full visual/listening checklist was completed. Accordingly T7.2 remains **partial**, not complete.

## Remaining acceptance and platform limits

- T7.2: finish the manual checklist above.
- T7.4: CI and docs are implemented, and local locked-environment checks pass. The hosted Ubuntu workflow is **not run**; its Linux CPU-only Torch dependency resolution is configured but runtime support is not claimed from a macOS run. No commit/push was requested or performed.
- Worker support is macOS/Linux POSIX; Windows is unsupported. Only macOS arm64 was executed locally. Filesystems must support same-filesystem atomic rename/hard links.
- Optional SpecAugment time warping, alternate FadeOutIn curves/floors, learned dataset normalization, resume, parallel workers, bundled RIRs, training and paper-preset reproduction are not implemented. They are outside the authorized essential scope; their absence is not hidden as completed functionality.

Algorithm references and the pinned FadeOutIn reference revision are recorded in PLAN.md. Implementation uses the published mathematical contract independently, without copying reference implementation code.
