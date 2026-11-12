# WaveForge development roadmap

Status: integrated application implemented; release acceptance is partial. Checkmarks identify verified tasks; T7.2 and T7.4 remain partial for manual/hosted verification. No essential processing component is intentionally unimplemented. These stages deliver **one integrated application**, not separate versioned releases.

Product requirements and acceptance gates are defined in [SPEC.md](SPEC.md); implementation decisions are in [PLAN.md](PLAN.md). Task dependencies below refer to task IDs. Each task includes implementation and its relevant tests; stage 7 consolidates validation rather than postponing testing until the end.

Complete a task only after its completion criteria are demonstrated and relevant documentation reflects actual behavior. Report blocked prerequisites and skipped checks. Do not infer implementation authorization from this roadmap.

## 1. Audio ingestion and preprocessing

- [x] **T1.1 — Establish the processing foundation.** Depends on: approved documentation baseline. Covers: NFR-01, NFR-02, NFR-05. Define typed waveform/configuration/result contracts, validation, schema IDs, and float32/channel-axis conventions. Validate Python/dependency compatibility, introduce the minimal package/test scaffold, uv lockfile, Ruff, and mypy. **Done when:** a clean documented environment can import the core without the UI; invalid configurations and arrays are rejected; foundation tests and static checks pass. No feature should depend on an untested package-version assumption.
- [x] **T1.2 — Decode WAV and preserve metadata.** Depends on: T1.1. Covers: FR-01, FR-02, NFR-06. Implement local WAV ingestion and source identity. **Done when:** mono/stereo, silence, malformed/empty input, sample rate/count/duration, dtype, and source-preservation tests pass. This is the first end-to-end numerical implementation slice.
- [x] **T1.3 — Expand format and stream support.** Depends on: T1.2. Covers: FR-01, FR-02. Add SoundFile-supported formats and FFmpeg/ffprobe fallback, track selection, and decoder diagnostics. **Done when:** WAV, MP3, FLAC, M4A, and MP4 fixtures pass in the declared environment; missing decoder, no audio, and multiple-track cases have tested behavior; backend versions are recorded.
- [x] **T1.4 — Add preprocessing.** Depends on: T1.2. Covers: FR-03, NFR-01. Implement explicit trimming, channel handling, resampling, and peak/RMS normalization. **Done when:** known sample intervals, lengths, rates, gains, stereo relationships, silence, and invalid bounds match documented formulas and tolerances; source arrays/files remain unchanged.

Stage gate: **AC-01** passes after T1.3 and T1.4; unsupported codec prerequisites are documented, not hidden.

## 2. Spectrogram generation

- [x] **T2.1 — Implement STFT representations.** Depends on: T1.4. Covers: FR-04, FR-05. Add explicit window/FFT/hop/centering/padding controls, complex intermediates, and magnitude/power outputs. **Done when:** sinusoid/impulse tests verify bins, frame counts, shapes, magnitude-power identity, and short/invalid-input behavior.
- [x] **T2.2 — Implement Mel and Log-Mel.** Depends on: T2.1. Covers: FR-04, FR-05. Add Mel filters, frequency limits, scale/filter normalization, explicit logarithm/reference/floor/clipping choices, and optional per-example feature normalization. **Done when:** filters, numerical scaling, statistics, silence floors, and invalid frequency/empty-filter handling pass tests with resolved settings in metadata.
- [x] **T2.3 — Produce coordinates and feature contracts.** Depends on: T2.1, T2.2. Covers: FR-06, FR-20. Add time/frequency coordinates, offsets, representation units, and valid lengths. **Done when:** centered/noncentered frames and Mel bins align with known signals and metadata reconstructs coordinates.

Stage gate: **AC-02** passes; display choices cannot silently change exported features.

## 3. Augmentation processing engine

- [x] **T3.1 — Build validated pipeline execution.** Depends on: T1.4, T2.3. Covers: FR-08, FR-09, FR-10, NFR-02. Add ordered stable stage IDs, domain validation, config save/reload, probability gates, deterministic RNG contexts, and provenance. **Done when:** invalid orders fail before processing; disabled/zero-probability stages are exact skips; replay and reordered input tests preserve decisions; selected stage results can be retained for inspection.
- [x] **T3.2 — Add speed perturbation and time stretching.** Depends on: T3.1. Covers: FR-07, FR-08. Implement positive fixed/discrete/range rates and documented algorithm parameters. **Done when:** rate-one identity, length rounding, speed pitch direction, stretch pitch tolerance, empty-result rejection, and replay tests pass.
- [x] **T3.3 — Add white noise.** Depends on: T3.1. Covers: FR-07, FR-08. Implement SNR and absolute dBFS modes with explicit channel behavior. **Done when:** measured RMS/SNR matches target tolerances; silent channels, probability boundaries, finite values, and deterministic noise seeds are tested.
- [x] **T3.4 — Add RIR convolution.** Depends on: T3.1, T1.3. Covers: FR-07, FR-08. Implement user-supplied RIR loading, rate/channel validation, normalization choice, wet/dry mixing, and full-tail/trim options. **Done when:** an impulse reproduces the chosen RIR, tail lengths and mixtures match independent calculations, invalid/zero-energy assets fail clearly, and RIR identity is recorded.
- [x] **T3.5 — Add research-defined FadeOutIn.** Depends on: T3.1. Covers: FR-07, FR-08, FR-11. Implement the specified discrete envelope, initial `16 / 0.02 / 1.0` configuration, overlap multiplication, multichannel envelope, and short-segment diagnostic. Record reference revision and paper/code discrepancies. **Done when:** exact even/odd ramps, zero minima, unchanged outer samples/length/rate, repeated/overlapping segments, zero segments, tiny inputs, and seed replay pass; no reference-equivalence or model-accuracy claim is made.
- [x] **T3.6 — Add SpecAugment masking.** Depends on: T3.1, T2.2. Covers: FR-07, FR-08, FR-09. Implement time/frequency mask counts, widths, fills, and channel policy on Mel/Log-Mel. **Done when:** masks remain within bounds; zero widths, overlaps, large requested widths, fill units, shape preservation, and deterministic sampling are tested. Time warping is optional.
- [x] **T3.7 — Verify combined pipelines.** Depends on: T3.2, T3.3, T3.4, T3.5, T3.6. Covers: FR-07–11. **Done when:** individual methods and valid reordered combinations produce traceable outputs; illegal domain transitions fail; config reload and realized-parameter replay agree within documented tolerances.

Stage gate: **AC-03** passes for all six methods, not only individual demonstrations.

## 4. Interactive visualizations

- [x] **T4.1 — Build the integrated UI shell.** Depends on: T1.3, T3.1. Covers: FR-01, FR-08, FR-10, NFR-04. Add Import, Pipeline, Inspector, Dataset Builder, and Export navigation, validated controls, explicit processing actions, and session configuration. **Done when:** controls produce the same config used by core tests, invalid settings produce actionable feedback, and reruns preserve a realization without duplicate processing.
- [x] **T4.2 — Add waveform/feature comparison views.** Depends on: T4.1, T2.3, T3.7. Covers: FR-06, FR-12. Plot actual original, baseline, and augmented arrays with physical coordinates and comparable scales. **Done when:** plot-data tests verify values/coordinates; duration differences and playback-only gain are labeled; feature-only augmentation never claims a reconstructed waveform.
- [x] **T4.3 — Add stage inspection and bounded previews.** Depends on: T4.2. Covers: FR-13, NFR-03, NFR-04. Add stage selection, statistics, provenance, stale indicators, and display-only reduction. **Done when:** selected statistics match actual arrays, changed config invalidates previews, cache limits are enforced, and full tensors remain unchanged by plot reduction.

Stage gate: **AC-04** passes, including FadeOutIn waveform and spectrogram comparisons. Dataset/Export views become fully functional through stages 5–6.

## 5. Dataset Builder

- [x] **T5.1 — Define dataset records and export handoff.** Depends on: T1.3, T3.1. Covers: FR-14, FR-17, FR-20. Add directory/CSV/JSONL imports, path/ID/hash validation, annotation constraints, and the `ExportRecord`/writer interface used by the worker. **Done when:** missing files, conflicting IDs, exact duplicates, labels/transcripts, and relative paths are tested; writer contract covers lineage, lengths, provenance, and failure reporting. This contract precedes concrete serializers in stage 6.
- [x] **T5.2 — Implement group-safe splitting and variants.** Depends on: T5.1, T3.7. Covers: FR-15, FR-16. Assign splits before generating segments/variants; preserve supplied splits and enforce source/content/group equivalence. **Done when:** no group crosses splits; seeded assignments are stable; impossible ratios/conflicts fail; configured variant/baseline counts and training-only defaults are verified.
- [x] **T5.3 — Implement the local batch worker.** Depends on: T5.1, T5.2. Covers: FR-18, NFR-03, NFR-06. Add immutable jobs, incremental writer calls, disk-backed status/events, resource guards, per-item failures, cancellation, and interruption detection. **Done when:** a test writer demonstrates bounded tensor retention and accurate count/status transitions; global failures stop clearly; cancellation/crash tests do not mark missing items successful. Final persistent-output acceptance depends on T6.4.
- [x] **T5.4 — Implement explicit length policies.** Depends on: T5.2, T5.3. Covers: FR-17. Add variable-length passthrough, padding/cropping, and segmentation with valid lengths/offsets. **Done when:** masks/counts/offsets are correct, derivatives inherit splits, and transcribed crops/segments without compatible annotations are rejected.
- [x] **T5.5 — Connect Dataset Builder to the UI.** Depends on: T4.1, T5.3, T5.4. Covers: FR-14–18. Add validation summaries, split/variant configuration, immutable submission, progress/error polling, and cancellation. **Done when:** reruns do not duplicate jobs; settings changes cannot mutate a running job; failures and partial status are visible. Persistent exports are completed in T6.4.

Stage gate: core **AC-05** behavior passes; complete application acceptance also requires stage 6 serializers and integration.

## 6. Tensor export and metadata

- [x] **T6.1 — Implement NumPy serialization.** Depends on: T5.1, T5.4. Covers: FR-19, FR-21. Write per-item `.npy` and `.npz` without object arrays or whole-corpus accumulation. **Done when:** independent loads preserve values, dtype, layout, and variable lengths for waveform/features and named archive members.
- [x] **T6.2 — Implement PyTorch serialization.** Depends on: T5.1, T5.4. Covers: FR-19, FR-21. Write CPU tensors or dictionaries of tensors with no custom objects. **Done when:** supported safe loading works independently of WaveForge, preserving shape/dtype/values; unavailable optional PyTorch installation produces a clear capability message.
- [x] **T6.3 — Implement manifests and atomic publication.** Depends on: T6.1, T6.2. Covers: FR-20, FR-21, NFR-06. Add run configuration/environment snapshots, relative artifact references, realized stage provenance, errors, and completion report. **Done when:** all required metadata is present; moved directories remain loadable; write failures, existing destinations, and interruptions produce no false-success rows or silent overwrites.
- [x] **T6.4 — Integrate worker, exports, and UI.** Depends on: T5.5, T6.3, T4.3. Covers: FR-12–21. **Done when:** a labeled dataset runs from import through split-safe augmentation and persistent exports in all three formats; UI reports match disk manifests; a matching preview context produces the same numerical item; optional originals and partial failures are accounted for.

Stage gate: **AC-05** and **AC-06** pass end to end. No training integration is required beyond independently loading the numerical outputs.

## 7. Testing, validation, and integration

- [x] **T7.1 — Consolidate numerical and replay regressions.** Depends on: T6.4. Covers: NFR-01, NFR-02; AC-01–06. **Done when:** the suite covers silence, tones, impulses, stereo, very short/corrupt inputs, invalid settings, overlapping fades, probability boundaries, RIR tails, mask bounds, and independent format round-trips with documented tolerances.
- [ ] **T7.2 — Verify UI workflows and failure recovery.** Depends on: T6.4. Covers: NFR-04–06; AC-04–07. **Done when:** automated UI/core integration checks and a recorded manual visualization/playback checklist cover individual previews, combinations, stage inspection, stale state, unavailable codecs, full/unwritable destinations, cancellation, and worker interruption.
- [x] **T7.3 — Establish resource evidence.** Depends on: T6.4. Covers: NFR-03; AC-07. Select and record benchmark hardware and corpus characteristics. **Done when:** measured peak memory does not accumulate tensors as file counts increase at fixed maximum input size; oversized recordings produce guarded diagnostics; UI progress remains observable; documented limits are supported by results.
- [ ] **T7.4 — Add CI and finalize user documentation.** Depends on: T7.1, T7.2, T7.3. Covers: NFR-01–06; AC-01–07. **Done when:** a clean locked environment passes lint/type/tests, a decoder-enabled job verifies required formats, all skips are reported, and README setup/launch/export examples are verified against the implemented app. Update specification, plan, and task status together; do not mark incomplete optional work essential.

## Completion and optional backlog

The integrated application is complete when all essential tasks and AC-01–07 pass with recorded evidence. Optional enhancements from [SPEC.md](SPEC.md#8-optional-enhancements-and-unresolved-decisions) require separately scoped tasks; they do not create additional releases or block essential completion.

Next scoped task: finish **T7.2 manual visual/playback acceptance**, then run the configured **T7.4 hosted Linux CI** when repository publication is authorized. No additional feature implementation is implied. Optional enhancements remain unimplemented and separately scoped.

## Implementation evidence — 2026-11-12

- Stage 1: Python 3.12.14, locked dependencies including optional Torch installed; Ruff and mypy passed. `pytest tests/unit/test_foundation_audio.py` (9 passed); `pytest tests/integration/test_codecs.py` (7 passed, no skips), FFmpeg 9.0.2. Required formats, multi-track selection, no-audio and missing decoder exercised.

- Stage 2: `pytest tests/unit/test_features.py` (5 passed), Ruff and mypy passed. Independent DFT, magnitude/power, impulse, time/frequency axes, Slaney area, log ratios/floors, normalization and invalid/short input checks. Expected librosa warnings for deliberate tiny-input/empty-filter tests.

- Stage 3: `pytest tests/unit/test_augmentations.py` (11 passed), Ruff and mypy passed. All six combined and individually exercised; rate/pitch, exact fade overlaps, mask replay, measured SNR, RIR tails, probability 0/1 and immutable inputs verified. FadeOutIn reference `perturb.py` last-change commit: `74a25ca418bd566f97c16e36a1cc336fb7545fc6` (2025-08-16), inspected 2026-11-12; independent implementation of SPEC equations, no copied reference code.

- Stage 4: display-adapter test and 2 Streamlit AppTests passed. Preview processing, stage selection, stale indication, parameter rejection and rerun preservation checked; Ruff/mypy passed. Full-array statistics, exact selected extrema and display-only aggregation/playback verified. Manual browser/playback acceptance remains in T7.2.

- Stages 5–6: 5 dataset core tests and 9 export integration tests passed, including all formats, labels/transcripts, content/group splitting, variable lengths, segmentation/padding, cancellation, failed writes, interruption detection, moved exports, subprocess execution and independent safe Torch load. Preview/batch arrays matched exactly. Ruff/mypy passed. Subsequent AppTests verified dataset submission, immutable running settings, progress matching manifest counts, cancellation and error reporting; T5.5 is complete.


## Final acceptance status

| Task/gate | Status | Evidence or remaining work |
| --- | --- | --- |
| T1.1–T6.4 | Implemented and automated checks passed | Numerical/core, real codecs, all export formats, real worker and Streamlit workflows; see docs/VERIFICATION.md |
| T7.1 | Complete | Full regression suite and numerical tolerances recorded in docs/VERIFICATION.md |
| T7.2 | **Partial** | AppTests and browser preview passed; full manual visualization/listening/failure checklist remains unchecked |
| T7.3 | Complete for declared benchmark | Apple M2: 10 vs 100 fixed-duration sources, 189.61 vs 190.94 MiB peak RSS; previous derived tensor release and resource rejection tested |
| T7.4 | **Partial** | CI workflow, README and locked clean installation implemented/locally verified; hosted Linux CI has not run, and T7.2 remains open |
| AC-01–03, AC-05–06 | Local automated evidence passed | Required codecs, features, six augmentations, labeled datasets, portable exact tensor exports |
| AC-04 | Automated evidence passed; manual checks partial | Plot-data/statistics parity, stage/state checks and browser preview; full visual/listening checklist still required |
| AC-07 | Local numerical/resource evidence passed; overall acceptance partial | Missing manual/hosted-platform acceptance prevents a complete-release claim |

Unimplemented essential functionality: none knowingly omitted. Unimplemented optional/out-of-scope work is listed in SPEC section 8 and docs/VERIFICATION.md. Windows is not supported by the current POSIX worker. No commits, pushes, publication or deployment were performed.


Final checks (2026-11-12): **73 passed, 0 skipped**, 8 expected librosa short-input/empty-filter warnings, in both the development environment and a freshly rebuilt non-editable locked installation. Ruff check passed; Ruff format check passed (37 files); mypy passed (19 source files); `git diff --check` passed. Installed core imported under `python -I` without importing Streamlit. Real localhost startup, the synthetic-audio-to-export example and the README numerical loader were verified. The example reloaded waveform `[2,16000]` and features `[2,40,101]`, both float32. See [verification details](docs/VERIFICATION.md) for tolerances, benchmark results and the explicitly incomplete manual/hosted checks.
