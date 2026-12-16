## Simple UI redesign scope

- [x] One-screen English flow with a single A/B player, ordered editable chips, one effect panel, Preview / Apply / Cancel, and new-file WAV download.
- [x] Show real paired Log-Mel examples for all ten techniques; mark SpecAugment's actual masks and explain its visual-only WAV behavior.
- [x] Add light cream/blue/peach styling, hover/press/focus feedback, reduced-motion handling, and processing/error controls.
- [x] Browser acceptance with a synthetic WAV: two effects, A/B timestamp clamp, edit/remove, Preview/Cancel, exact downloaded WAV bytes, SpecAugment visual masking, and keyboard focus ring.
- [ ] Physical audible playback assessment; browser Play/Pause and progressing timestamp were observed, but audio loopback was unavailable in this session.

## WaveForge Simple v2 scope

- [x] Replace the entry point with a one-screen open → steps → compare → WAV flow using the v1 engine.
- [x] Expose four preprocessing operations and all six augmentations through named presets, including RIR upload and actual SpecAugment feature images.
- [x] Share rendered float32 WAV bytes between current playback and download; clear current playback/download on rerender or error.
- [x] Accept a 2.7 MB, three-minute stereo MP3 by bounding decoded samples and internal feature work appropriately; show the decoded-audio limit in the interface.
- [ ] Complete browser playback and download acceptance on the target machine; automated entry-point and byte round-trip evidence is recorded in the final task report.

The v1 research backlog below remains historical for this branch.

# WaveForge development roadmap

Status: independent guided implementation on publication branch `waveforge_v1`. The core, worker, exports, and five-screen UI have been implemented; acceptance checks are in progress. Checkboxes below remain evidence gates, not a count of files written. These stages deliver **one integrated application**.

The requested five-screen workflow supersedes the original navigation labels in T4.1/T5.5. Details, algorithms, guards, and deviations are documented in [architecture record](docs/ARCHITECTURE.md).

## Verified guided implementation — 2026-11-16

See [VERIFICATION.md](docs/VERIFICATION.md) for exact commands, tested versions, browser steps, and benchmark measurements. Prior implementation regression result (not rerun during publication cleanup): **53 passed, zero skipped**; mypy passed for 13 source files; Ruff lint and formatting passed for 21 Python files; locked offline environment synchronization and `git diff --check` passed. Two deliberate short-input/empty-filter tests emitted expected library warnings.

All five screens and all six numerical methods are implemented. The complete browser smoke run processed three synthetic stereo recordings into four split-safe NPZ tensors with zero failures. Automated tests also independently loaded NPY/NPZ/PT waveform and feature tensors and verified preview/batch equality.

Checked items below have their scoped evidence in the test suite and verification record. Unchecked items can contain substantial working implementation; they remain unchecked because their broader completion criteria are not fully demonstrated:

| Open task | Implemented evidence | Remaining acceptance work |
| --- | --- | --- |
| T4.3 | Intermediate inspection, accurate statistics, stale labels, one-realization preview, 256 MiB retained-intermediate guard | Stress the maximum preview retention boundary and comprehensive stale-state UI transitions |
| T5.3 | Immutable subprocess jobs, incremental publication, cancellation before/after an item, injected storage failures, dead-PID interruption reporting, measured bounded batch RSS | Terminate a real worker during publication and exercise actual filesystem exhaustion |
| T6.4 | Five-screen E2E, all serializer round-trips, annotations, partial failures, moved exports, matching preview tensors | Close the outstanding inspector/worker acceptance dependencies above |
| T7.1 | 53 scientific, state, codec, dataset/export, visualization, and UI regressions | Consolidate regressions after the remaining worker/preview acceptance cases |
| T7.2 | Recorded desktop browser smoke flow and automated save/run confirmation/cancellation | Physical audio audition and expanded manual recovery/browser matrix |
| T7.4 | Locked install/launch docs and local static/test checks verified | Add/run hosted CI and validate additional platforms; hosted CI is not yet configured |

No roadmap gate is declared universally complete while these integration/acceptance checks remain open. No training, paper presets, durable resume, bundled RIRs, or remote deployment was performed.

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
- [ ] **T4.3 — Add stage inspection and bounded previews.** Depends on: T4.2. Covers: FR-13, NFR-03, NFR-04. Add stage selection, statistics, provenance, stale indicators, and display-only reduction. **Done when:** selected statistics match actual arrays, changed config invalidates previews, cache limits are enforced, and full tensors remain unchanged by plot reduction.

Stage gate: **AC-04** passes, including FadeOutIn waveform and spectrogram comparisons. Dataset/Export views become fully functional through stages 5–6.

## 5. Dataset Builder

- [x] **T5.1 — Define dataset records and export handoff.** Depends on: T1.3, T3.1. Covers: FR-14, FR-17, FR-20. Add directory/CSV/JSONL imports, path/ID/hash validation, annotation constraints, and the `ExportRecord`/writer interface used by the worker. **Done when:** missing files, conflicting IDs, exact duplicates, labels/transcripts, and relative paths are tested; writer contract covers lineage, lengths, provenance, and failure reporting. This contract precedes concrete serializers in stage 6.
- [x] **T5.2 — Implement group-safe splitting and variants.** Depends on: T5.1, T3.7. Covers: FR-15, FR-16. Assign splits before generating segments/variants; preserve supplied splits and enforce source/content/group equivalence. **Done when:** no group crosses splits; seeded assignments are stable; impossible ratios/conflicts fail; configured variant/baseline counts and training-only defaults are verified.
- [ ] **T5.3 — Implement the local batch worker.** Depends on: T5.1, T5.2. Covers: FR-18, NFR-03, NFR-06. Add immutable jobs, incremental writer calls, disk-backed status/events, resource guards, per-item failures, cancellation, and interruption detection. **Done when:** a test writer demonstrates bounded tensor retention and accurate count/status transitions; global failures stop clearly; cancellation/crash tests do not mark missing items successful. Final persistent-output acceptance depends on T6.4.
- [x] **T5.4 — Implement explicit length policies.** Depends on: T5.2, T5.3. Covers: FR-17. Add variable-length passthrough, padding/cropping, and segmentation with valid lengths/offsets. **Done when:** masks/counts/offsets are correct, derivatives inherit splits, and transcribed crops/segments without compatible annotations are rejected.
- [x] **T5.5 — Connect Dataset Builder to the UI.** Depends on: T4.1, T5.3, T5.4. Covers: FR-14–18. Add validation summaries, split/variant configuration, immutable submission, progress/error polling, and cancellation. **Done when:** reruns do not duplicate jobs; settings changes cannot mutate a running job; failures and partial status are visible. Persistent exports are completed in T6.4.

Stage gate: core **AC-05** behavior passes; complete application acceptance also requires stage 6 serializers and integration.

## 6. Tensor export and metadata

- [x] **T6.1 — Implement NumPy serialization.** Depends on: T5.1, T5.4. Covers: FR-19, FR-21. Write per-item `.npy` and `.npz` without object arrays or whole-corpus accumulation. **Done when:** independent loads preserve values, dtype, layout, and variable lengths for waveform/features and named archive members.
- [x] **T6.2 — Implement PyTorch serialization.** Depends on: T5.1, T5.4. Covers: FR-19, FR-21. Write CPU tensors or dictionaries of tensors with no custom objects. **Done when:** supported safe loading works independently of WaveForge, preserving shape/dtype/values; unavailable optional PyTorch installation produces a clear capability message.
- [x] **T6.3 — Implement manifests and atomic publication.** Depends on: T6.1, T6.2. Covers: FR-20, FR-21, NFR-06. Add run configuration/environment snapshots, relative artifact references, realized stage provenance, errors, and completion report. **Done when:** all required metadata is present; moved directories remain loadable; write failures, existing destinations, and interruptions produce no false-success rows or silent overwrites.
- [ ] **T6.4 — Integrate worker, exports, and UI.** Depends on: T5.5, T6.3, T4.3. Covers: FR-12–21. **Done when:** a labeled dataset runs from import through split-safe augmentation and persistent exports in all three formats; UI reports match disk manifests; a matching preview context produces the same numerical item; optional originals and partial failures are accounted for.

Stage gate: **AC-05** and **AC-06** pass end to end. No training integration is required beyond independently loading the numerical outputs.

## 7. Testing, validation, and integration

- [ ] **T7.1 — Consolidate numerical and replay regressions.** Depends on: T6.4. Covers: NFR-01, NFR-02; AC-01–06. **Done when:** the suite covers silence, tones, impulses, stereo, very short/corrupt inputs, invalid settings, overlapping fades, probability boundaries, RIR tails, mask bounds, and independent format round-trips with documented tolerances.
- [ ] **T7.2 — Verify UI workflows and failure recovery.** Depends on: T6.4. Covers: NFR-04–06; AC-04–07. **Done when:** automated UI/core integration checks and a recorded manual visualization/playback checklist cover individual previews, combinations, stage inspection, stale state, unavailable codecs, full/unwritable destinations, cancellation, and worker interruption.
- [x] **T7.3 — Establish resource evidence.** Depends on: T6.4. Covers: NFR-03; AC-07. Select and record benchmark hardware and corpus characteristics. **Done when:** measured peak memory does not accumulate tensors as file counts increase at fixed maximum input size; oversized recordings produce guarded diagnostics; UI progress remains observable; documented limits are supported by results.
- [ ] **T7.4 — Add CI and finalize user documentation.** Depends on: T7.1, T7.2, T7.3. Covers: NFR-01–06; AC-01–07. **Done when:** a clean locked environment passes lint/type/tests, a decoder-enabled job verifies required formats, all skips are reported, and README setup/launch/export examples are verified against the implemented app. Update specification, plan, and task status together; do not mark incomplete optional work essential.

## Completion and optional backlog

The integrated application is complete when all essential tasks and AC-01–07 pass with recorded evidence. Optional enhancements from [SPEC.md](SPEC.md#8-optional-enhancements-and-unresolved-decisions) require separately scoped tasks; they do not create additional releases or block essential completion.

Recommended next scoped task: finish the outstanding acceptance checks above, then add hosted CI without changing the established numerical contracts. Core application development and its verification evidence are no longer documentation-only.
