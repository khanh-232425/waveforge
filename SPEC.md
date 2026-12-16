# WaveForge product specification

Status: v1 research contract retained for the numerical engine. WaveForge Simple v2 adds the single-file interface contract below. The guided implementation is historical on this branch. Implementation and verification evidence are tracked in [TASKS.md](TASKS.md) and [architecture record](docs/ARCHITECTURE.md); requirements here do not imply completed acceptance.

The guided branch uses five screens: Data selection → Pipeline library → Pipeline workspace → Review & run → Results. Augmentation edits, pipeline draft, saved JSON, and immutable confirmed run are separate states. Saving stage edits does not save the pipeline. Pipeline save/delete and processing run require explicit confirmation. Unapplied edits must be saved or explicitly discarded; running an unsaved draft never overwrites a saved pipeline. Grey/green indicate disabled/enabled techniques, an outline indicates selection, red indicates invalid settings, and amber indicates unapplied/unsaved changes.

## WaveForge Simple UI contract

This branch provides a single-screen, single-file flow: Open Audio → Add Effect → compare Original / Edited → Save WAV, with Change File as a secondary action. A single player has one Play/Pause control, one progress control, and a persistent Original / Edited toggle. Switching keeps the playback timestamp and clamps it to the shorter version. Applied steps appear as ordered chips with edit and remove actions.

Add Effect opens one panel. Selecting a technique replaces the panel content with its settings; Preview renders a candidate without changing the applied chain, Apply commits it, and Cancel discards it. A real Before / After Log-Mel example uses up to the first 12 seconds of the user's recording. Both images in a pair share frequency coordinates and color limits; timeline differences remain visible. The example uses a fixed labeled preset and does not recompute on every control click. SpecAugment fills masks with the feature minimum in dB, outlines actual masked time/frequency regions, and has a visual preview rather than an audio Preview button. It is explicitly visual-only for WAV playback/export.

The UI includes trimming, channel handling, sample-rate conversion, normalization, and all six v1 augmentations. It maps plain-English presets to validated v1 configurations. Room presets use generated, deterministic synthetic impulse files through the existing RIR stage; a user impulse upload remains available. The FadeOutIn research preset retains 16 segments and 0.02 ratio. Preprocessing follows its fixed core order, waveform effects append in chosen order, and SpecAugment is last.

The 128 MB upload limit and 32-million-decoded-sample limit remain. Current playback and Save WAV are absent or disabled while the applied result is rendering or invalid. Preview and Apply share one deterministic candidate realization; the Edited player and downloadable float32 WAV use the same bytes. Saving never overwrites the source. The v1 numerical engine and scientific conventions remain authoritative.

## 1. Purpose and scope

WaveForge will convert audio recordings into numerical tensors through inspectable, configurable, reproducible processing pipelines. Its users are audio researchers, machine-learning practitioners, and students. The initial deployment is a local, single-user browser application supporting workstation datasets containing thousands of recordings.

**Essential** requirements below belong to the complete integrated application. **Optional** enhancements are separated in section 8. Proposed defaults are design choices rather than universal research recommendations. Implementation approaches belong in [PLAN.md](PLAN.md); dependencies and progress belong in [TASKS.md](TASKS.md).

Neural-network training, ASR inference, hosted multi-user infrastructure, and distributed processing are outside scope. WaveForge must not claim that an augmentation improves model accuracy without a separate experiment.

## 2. User workflows

### Inspect a recording

Import a file, view its original metadata and decoded waveform, choose preprocessing settings, and generate a spectrogram. Inspect tensor dimensions, dtype, numerical statistics, and axes. Invalid parameters produce actionable feedback before processing.

### Design and compare pipelines

Choose augmentations, parameters, probabilities, execution order, and seed. Preview an individual method or a complete combination. Select an intermediate stage and compare its actual output with the original and final output. Save and reload the configuration. Explicit rerolling generates a new realization; ordinary UI interactions preserve the current realization.

### Build a dataset

Import uploads, a local directory, or a manifest; attach optional labels/transcripts and grouping identifiers. Validate inputs, allocate source groups to splits, configure variants and length handling, then run the same pipeline used for previews. Inspect progress and per-item errors. Export successful tensors with manifests and a report identifying incomplete or failed items.

### Reuse an export

Load numerical files in an external NumPy or PyTorch training pipeline. Recover dimensions, lengths, source lineage, splits, feature settings, and augmentation provenance without depending on the WaveForge UI.

## 3. Essential functional requirements

### Audio ingestion and preprocessing

- **FR-01 — Inputs:** Import individual and multiple files. Support WAV, MP3, FLAC, M4A, and MP4 audio extraction when the required decoder/codec is installed. Allow other decoder-supported formats without promising universal codec support. Expose selection among multiple audio tracks and record the selected track; report files with no audio.
- **FR-02 — Metadata:** Display original and current sample rate, duration, channel count, and sample count per channel. Preserve source names and identities. Distinguish container-reported metadata from decoded counts when they differ.
- **FR-03 — Preprocessing:** Support explicit resampling, channel preservation/selection/downmixing, time-based trimming, and configurable normalization. Make operation order visible. Preserve source files; report numerical failures rather than silently repairing or clipping data.

### Feature extraction

- **FR-04 — Representations:** Produce STFT magnitude or power, Mel, and Log-Mel numerical features. Distinguish complex STFT coefficients, magnitude, power, and display-only logarithmic conversion.
- **FR-05 — Parameters:** Expose sample rate, FFT size, window length, hop length, window function, Mel bins, minimum/maximum frequency, normalization, magnitude/power scaling, and logarithmic settings. Also expose implemented centering, padding, Mel-scale/filter normalization, and other supported algorithm parameters with units, constraints, and explicit defaults. Arbitrary library internals need not become controls.
- **FR-06 — Scientific axes:** Derive time/frequency coordinates from the actual settings and output shape. Label Mel coordinates honestly; do not present Mel bins as evenly spaced linear-Hz bins. Label color units and logarithmic references.

### Pipelines and augmentation

- **FR-07 — Six methods:** Include speed perturbation, time stretching, white noise injection, RIR convolution, FadeOutIn, and SpecAugment. Document mathematical behavior, parameters, domains, and effects on length, pitch, amplitude, and annotations.
- **FR-08 — Controls:** Independently enable/disable stages, adjust supported parameters, control per-stage probability, configure seeds, and combine/reorder methods where valid. Provide individual previews and comparisons. Disabled/skipped stages remain visible in provenance.
- **FR-09 — Domain validation:** Apply waveform methods before feature extraction. Apply SpecAugment to supported Mel/Log-Mel features. Reject incompatible ordering/representations; never silently reorder stages or imply masked features have an exact augmented waveform.
- **FR-10 — Reusable and reproducible runs:** Save/reload validated configurations. Identical input, configuration, seed, and supported environment must reproduce random decisions and numerical results within declared tolerances. Record sampled parameters and outcomes; changing file iteration order must not change a source's realization.
- **FR-11 — FadeOutIn:** Follow the research contract below, including reference discrepancies and explicit WaveForge edge policies.

### Interactive visualization

- **FR-12 — Comparisons:** Show original/augmented waveforms where available and spectrograms generated from actual arrays. Distinguish decoded original, preprocessed baseline, and augmented output. Support shared display scales and correctly reflect duration-changing methods.
- **FR-13 — Stage inspection:** Select intermediate stages and inspect shape, dtype, finite-value status, min/max, mean, standard deviation, and waveform RMS where applicable. Plot interactions and display reduction must not alter processing tensors. Identify the realization/configuration producing visible data.

### Dataset Builder

- **FR-14 — Import and annotations:** Import local directories and CSV/JSONL manifests as well as uploads. Preserve optional labels/transcripts and supplied source/group IDs. Validate missing files, duplicate IDs, and conflicting annotations. Match entries by explicit path or ID, never ambiguous basename alone.
- **FR-15 — Variants:** Apply a shared pipeline with a configurable nonnegative number of augmented variants per source. Optionally preserve an unaugmented sample: the same deterministic preprocessing/features with stochastic augmentation disabled. Report probability-based no-ops rather than promising every variant differs.
- **FR-16 — Leakage prevention:** Assign train/validation/test splits before augmentation or segmentation. Keep a recording and all derivatives in one split; honor speaker/session group IDs. Detect exact duplicate files by content identity and group them together or reject conflicts. Default to training-only augmentation.
- **FR-17 — Variable lengths:** Preserve variable lengths by default. Offer explicit padding, cropping, or segmentation with valid lengths, offsets, and masks or equivalent metadata. Never silently truncate or discard channels. Reject unsupported transformations of timestamped annotations.
- **FR-18 — Batch execution:** Process incrementally without retaining all waveforms, variants, or intermediates in memory. Show pending/running/completed/failed counts and per-item diagnostics. Support cooperative cancellation between items and accurate partial-output reports. Distinguish failed, interrupted, cancelled, and completed jobs.

### Exports

- **FR-19 — Numerical formats:** Export PyTorch tensors (`.pt`), NumPy arrays (`.npy`), and compressed NumPy archives (`.npz`). Images cannot substitute for numerical outputs. Support selected waveform or feature outputs; identify the representation explicitly.
- **FR-20 — Provenance:** Export machine-readable layout, dimensions, dtype, original filename/source identity, audio/feature settings, ordered augmentations and actual parameters, probability outcomes, seeds, valid lengths, offsets, splits, and optional labels/transcripts. Include configuration/schema and environment versions.
- **FR-21 — Integrity:** Produce portable manifests referencing actual files. Never silently overwrite exports. A failed write must not appear as a successful sample. Verify round-trips independently of the UI; loading arrays/tensors must not require WaveForge-specific Python objects.

### FadeOutIn research contract

FadeOutIn models temporary amplitude fluctuations associated with speaker–microphone movement. It selects waveform intervals and applies a linear fade-out followed by a linear fade-in. It preserves sample count, sample rate, and duration. It is neither a recording-boundary fade nor spectrogram time masking.

The initial research configuration is **16 segments**, **segment length ratio 0.02**, and **participation probability 1.0 when enabled**. The paper describes 2% segments and evaluates counts 8, 12, and 16 at full participation. [Mengke and Mihajlik, 2026](https://link.springer.com/article/10.1186/s13636-026-00451-8)

The published `FadeInOutPerturbation` constructor instead defaults to **4 segments and ratio 0.03**. Its segments can overlap; successive fades multiply existing values. WaveForge adopts the research configuration above while documenting this difference. [Published implementation](https://github.com/mengkedalaigit/FadeOutIn/blob/main/perturb.py)

Required behavior:

1. Let `T` be the sample count entering this stage and `L = floor(ratio × T)`.
2. Independently sample starts uniformly from the inclusive integer interval `[0, T − L]`; overlaps and repeated starts are allowed.
3. Split each interval into `floor(L/2)` and `ceil(L/2)` samples. Use endpoint-inclusive linear ramps from 1 to 0 and then 0 to 1.
4. Multiply all channels by the same envelope. In overlaps, multiply envelopes; do not replace earlier effects. Preserve samples outside selected intervals.
5. Record seed, participation, starts, lengths, and skip reasons. Participation is a Bernoulli decision per source variant, not an exact dataset-wide quota.

Proposed WaveForge policies: accept nonnegative integer segment counts and ratios in `(0, 1]`; zero segments is an identity. If `L < 4`, skip with a diagnostic so both halves can represent their endpoints. Base the ratio on stage input, which may have changed length earlier. These are explicit implementation choices, not additional claims about the paper.

Minimum gain zero and linear curves define the baseline. Nonlinear curves and nonzero minimum gain are optional extensions. The research preset may use 16 kHz; the method must work at other supported rates. Tests and visual comparisons must demonstrate unchanged length, the expected envelope, and resulting spectrogram changes. No bitwise equivalence with the reference or ASR accuracy result is claimed.

## 4. Essential nonfunctional requirements

- **NFR-01 — Numerical correctness:** Document units, axes, shapes, scaling, and finite-value checks. Declare floating-point tolerances. Test synthetic signals and independent mathematics, not only library self-comparisons.
- **NFR-02 — Reproducibility:** Isolate generators; record seeds/configuration/environment. Guarantee random decision replay in the supported environment without promising bitwise equality across all hardware/library versions.
- **NFR-03 — Resources:** Keep audio/tensor memory proportional to the active recording and intermediates rather than dataset size. Use disk for large imports/outputs. Check limits and report oversized recordings before costly operations where feasible. Absolute limits and benchmark hardware remain open.
- **NFR-04 — Usability:** Provide understandable defaults, parameter help, actionable errors, progress, and stale-preview indicators. Separate advanced controls without hiding scientifically material choices.
- **NFR-05 — Maintainability:** Separate UI, processing, orchestration, and persistence. Reuse individually testable stages across preview/batch execution. Validate configuration/schema compatibility explicitly.
- **NFR-06 — Integrity and local operation:** Preserve source files. Keep audio local by default. Handle paths and decoder arguments safely. Never claim partial datasets are complete or execute arbitrary objects from configurations/manifests.

## 5. Components and input/output behavior

| Component | Inputs | Outputs |
| --- | --- | --- |
| Import/decoder | Files, uploads, manifests, track choice | Waveform, identity, original metadata, diagnostics |
| Preprocessing | Waveform, explicit settings | Waveform, updated rate/length/channel metadata |
| Pipeline engine | Waveform/features, stages, run context | Stage arrays, sampled parameters, warnings/errors |
| Feature extraction | Waveform, feature settings | Features, coordinates, units, layout metadata |
| Inspector | Stage arrays, provenance | Plots, statistics, comparisons |
| Dataset runner | Sources, splits, pipeline, variant/length policies | Incremental results, progress, error report |
| Exporter | Arrays, metadata, destination | Numerical files, configuration, manifests, run report |

Retain explicit channel axes: waveform `[channels, samples]`; features `[channels, frequency_or_mel_bins, frames]`. Default real storage is float32; complex STFT intermediates are complex64. Distinguish original counts from transformed/padded lengths. Mono retains a channel dimension of one.

## 6. Acceptance criteria

These are future acceptance gates, not completed checks.

| Gate | Requirements | Measurable evidence |
| --- | --- | --- |
| AC-01 | FR-01–03 | Required-format fixtures decode with documented prerequisites; metadata/preprocessing match expected rates, channels, lengths, and values. |
| AC-02 | FR-04–06 | Known tones/impulses yield expected bins/coordinates; scaling and Mel normalization pass checks; invalid settings fail clearly. |
| AC-03 | FR-07–11 | Six methods have identity/boundary, replay, and algorithm-specific tests; invalid domains fail; FadeOutIn tests cover exact envelopes, overlaps, and odd/even lengths. |
| AC-04 | FR-12–13 | Plots/statistics match stage arrays; preview/export parity is verified; SpecAugment exposes no fabricated waveform. |
| AC-05 | FR-14–18 | Labeled datasets preserve annotations/counts and split-safe groups; malformed inputs/cancellations are reported accurately. |
| AC-06 | FR-19–21 | Independent loading round-trips all formats with matching values, dtype, shape, metadata, and variable lengths. |
| AC-07 | NFR-01–06 | Core tests pass without UI; repeat/reorder runs preserve realizations; resource tests show no tensor accumulation; sources remain unchanged. |

## 7. Important edge cases

| Situation | Required handling |
| --- | --- |
| Empty/corrupt file, missing decoder, unsupported codec, no audio | Identify the failing file/stage; record a batch item failure. |
| Silence, near-zero energy, NaN/Inf | Avoid division by zero/log infinities; reject nonfinite data with context. |
| Invalid rate, trim, FFT/window/hop, frequency bounds | Reject before execution rather than silently changing settings. |
| Audio shorter than frame/fade interval | Apply a documented padding/skip/error policy and record it. |
| Incompatible audio/RIR channels | Apply selected channel policy or reject unsupported combinations. |
| Peaks above playback range | Report peaks; labeled playback-only scaling cannot alter exports. |
| Tiny dataset or large source groups | Report achieved split sizes; reject impossible nonempty splits instead of dividing groups. |
| Duplicate files, shared groups, conflicting splits | Preserve grouping and reject contradictory assignments. |
| Time changes with annotations | Preserve untimed text; reject unsupported timestamp changes. Do not invent transcripts for segmented speech. |
| Oversized input, full disk, worker crash, interrupted export | Report diagnostics and partial outputs; never mark unwritten files successful. |
| Parameter edits during a run | Keep running settings immutable; mark previews stale until recomputed. |

## 8. Optional enhancements and unresolved decisions

Optional: SpecAugment time warping beyond baseline time/frequency masking; nonlinear/nonzero-floor FadeOutIn; synthetic or bundled RIRs; dataset-wide normalization fitted on training data only; stratified group splitting; durable resume; parallel workers; additional exports; plot image export. These must not delay essential requirements.

Open decisions are tracked in [PLAN.md](PLAN.md#open-decisions-and-assumptions): tested dependencies/platforms, benchmark hardware/limits, RIR provenance/licensing, and timestamped annotation support. Defaults are user-supplied RIRs and untimed labels/transcripts. Open items do not authorize scope expansion into model training.
