## Simple UI redesign note

`app.py` still calls `waveforge.simple`, which owns the one-screen presentation and draft/applied states. The immutable v1 `PipelineConfig` and `execute` function remain the processing boundary. The audio player is an inline Streamlit iframe containing one browser `<audio>` element; Streamlit's media manager serves the same WAV byte stream passed to the download button. SciPy writes float32 WAV without a changing PEAK timestamp. The player swaps Original/Edited sources and restores the clamped timestamp after metadata loads. Preview stores candidate bytes separately from applied bytes. A changed preset clears the preview; Apply may reuse the candidate bytes, and an invalid applied render clears its bytes before exposing controls.

The spectrogram example uses the same bounded source clip before and after a fixed labeled preset. The v1 engine supplies both results; feature extraction uses shared settings and plots share one color axis. The example is retained by source, preceding steps, and technique so a preset click does not recalculate it. SpecAugment fills masks with the feature minimum in dB and outlines actual time/frequency masks; no audio Preview button is offered for that visual-only stage. Room presets generate small deterministic synthetic impulse files for the v1 RIR convolution. The interface remains in English and uses a light cream/blue/peach palette with focus and reduced-motion rules.

## Simple v2 implementation note

The `app.py` entry point calls `waveforge.simple`. This UI maps named presets to immutable v1 `PipelineConfig` objects and calls the shared `execute` engine. Streamlit reruns render synchronously; playback and download slots are cleared before processing. The source hash supplies the stable RNG source context. SpecAugment retains the actual feature arrays for its before/after plots; the WAV is the waveform before feature masking. The v1 five-screen design below is historical for this branch.

Simple v2 sets its own 32-million-sample decoded input cap while leaving the v1 default unchanged. Its internal Log-Mel feature stage uses a 512-sample hop and a 40-million-element feature guard, allowing ordinary multi-minute compressed files through the shared engine without removing SpecAugment support. These features are displayed only when SpecAugment is selected.

# WaveForge technical architecture

Status: original design rationale, now being maintained independently on `waveforge_v1`. The guided screen structure and concrete decisions in [architecture record](docs/ARCHITECTURE.md) supersede proposed defaults/layout below where explicitly noted. Actual verification is recorded in [TASKS.md](TASKS.md).

## Architecture and technology choices

Target a local, single-user application. Keep all signal processing in a Python package that knows nothing about Streamlit. Both preview and batch execution use this package; the UI only edits configuration, requests work, and presents results.

| Layer | Recommendation | Reason and tradeoff |
| --- | --- | --- |
| Runtime | Python 3.12 baseline, subject to dependency validation | Broad scientific tooling; a single language reduces integration overhead. |
| Frontend | Streamlit | Straightforward research controls and local deployment. Its rerun model requires explicit processing actions and a separate job lifecycle. |
| Numerical core | NumPy, SciPy, librosa | Explicit arrays, established DSP functions, and configurable features. CPU-first operation favors clarity over GPU throughput. |
| Decoder | SoundFile; FFmpeg/ffprobe fallback | SoundFile handles supported audio directly; FFmpeg expands codec/container coverage. External binary availability must be checked. |
| Visualization | Plotly | Interactive waveform and matrix heatmap inspection with explicit coordinates. Large plots require display-only reduction. |
| Tensor export | NumPy; PyTorch for `.pt` | Native interchange formats without making PyTorch the processing foundation. PyTorch can be an optional installation extra, but `.pt` remains a required capability of the complete app. |
| Jobs | One local worker process; disk-backed state | Separates UI responsiveness from computation without a broker or service deployment. Durable resume and multiple workers are optional. |
| Development | uv, pytest, Ruff, mypy | Lock dependencies, verify numerical behavior, standardize formatting/linting, and check typed boundaries. |

Streamlit reruns and state are documented in its [architecture guide](https://docs.streamlit.io/develop/concepts/architecture). SoundFile uses libsndfile for [supported audio formats](https://python-soundfile.readthedocs.io/en/latest/index.html); FFmpeg provides [stream selection and decoding](https://ffmpeg.org/ffmpeg.html). Plotly supports [matrix heatmaps and axis labels](https://plotly.com/python/heatmaps/). uv supports [project dependency and lockfile management](https://docs.astral.sh/uv/concepts/projects/).

Do not add a React frontend, REST service, database server, queue broker, NeMo training stack, or GPU dependency for this scope. If a later requirement needs these, document the reason before changing architecture. The reference FadeOutIn code informs the algorithm; it is not a dependency to import wholesale.

## Processing structure and interfaces

The normal processing route is:

`decode → trim/channel handling/resample/normalize → ordered waveform augmentations → feature extraction → feature augmentations → tensor length policy → export`

Waveform export may end before feature extraction. Segmentation, when requested, branches source recordings after deterministic preprocessing and before stochastic augmentation; split assignment always precedes that branching. A preview may retain selected stage results, while batch execution discards intermediates after use.

### Data contracts

These names describe future internal interfaces; no public API exists yet.

| Contract | Required information |
| --- | --- |
| `AudioBuffer` | Finite numerical samples `[C, T]`, sample rate, source ID, channel policy, original/current lengths and time origin |
| `FeatureTensor` | Array `[C, F, K]`, representation/units, physical coordinates, feature settings, valid frame count |
| `PipelineConfig` | Schema version; preprocessing; ordered stable stage IDs, parameters, enabled flags/probabilities; feature and output policies |
| `RunContext` | Root seed, source/segment/variant identity, configuration identity, environment information |
| `StageResult` | Output buffer/tensor, stage ID, actual parameters, probability outcome, status, warnings, and provenance |
| `DatasetRecord` | Relative/resolved input path, stable source ID/content hash, optional group, labels, transcript, supplied split |
| `ExportRecord` | Relative artifact path, identity/lineage, split, shape/dtype/layout, valid lengths/offsets, processing provenance |

Use typed dataclasses and explicit validators, with JSON-serializable configuration and metadata. Reject unknown schema versions and invalid fields; do not serialize executable callables or custom Python objects. Reusable pipeline JSON excludes deployment-specific job state. A UI control must map to the same validated parameter used in batch execution.

Retain channel axes, including mono. Store real values as float32 and complex STFT intermediates as complex64 by default; use higher precision for sensitive reductions or test references where needed. Reject nonfinite values at boundaries. Stages return new results and do not mutate shared source arrays. Metadata identifies numeric representation rather than inferring it from dtype.

Validate stage input/output domains before computation. Waveform augmentations can be reordered within the waveform domain, but are not assumed commutative. Feature extraction is the domain boundary. Baseline SpecAugment accepts Mel/Log-Mel, not raw complex STFT. There is no automatic inverse transform after masking.

### Ingestion and preprocessing

Probe metadata before expensive decoding where practical. Use SoundFile for supported files and FFmpeg for fallback formats; select an audio stream explicitly. Invoke subprocesses with argument lists, no shell interpolation, and bounded diagnostics/timeouts. Decode original rate/channels before explicit preprocessing. Record backend/version and stream selection because decoder outputs can differ.

Default preprocessing preserves rate and channels, applies no trim, and performs no amplitude normalization. A named speech preset may select 16 kHz, mono, and explicit feature settings. Defaults must be resolved and saved, never inherited silently from library defaults.

Define trim bounds in seconds on the decoded source timeline, using start-inclusive/end-exclusive samples with floor conversion; require `0 ≤ start < end ≤ duration`. Downmix by arithmetic channel mean when chosen, or retain/select channels. Use band-limited resampling (librosa's explicitly selected soxr backend), record the method, and define output length rounding. Resampling changes sample rate while preserving physical duration to rounding precision; speed perturbation retains the nominal rate while changing duration/pitch.

Support no normalization, peak normalization, and RMS normalization. For target amplitude `a`, peak mode uses `a / max(abs(x))`; RMS mode uses `a / sqrt(mean(x²))`. Apply one gain across channels by default to preserve relative levels. Silence is an identity with a diagnostic. Do not silently limit peaks; report values outside playback range. Dataset-wide learned normalization is optional and must fit training data only.

### Features and coordinate conventions

For waveform `x`, compute the windowed DFT `X[k,m] = Σ x_m[n] w[n] exp(−2πikn/N)` with FFT length `N`. Magnitude is `abs(X)` and power is `abs(X)²`. Mel features apply a documented nonnegative filterbank to the selected magnitude/power representation. Expose Slaney/HTK scale choices and filter normalization explicitly. [librosa STFT reference](https://librosa.org/doc/0.11.0/generated/librosa.stft.html)

Specify `n_fft > 0`, `0 < win_length ≤ n_fft`, `hop_length > 0`, positive Mel count, and `0 ≤ fmin < fmax ≤ sample_rate/2`. Expose supported window names, centering and pad mode. Reject degenerate empty Mel filters. Default short-signal handling uses explicit constant padding when centering is enabled; with centering disabled, reject a signal shorter than `n_fft` unless a padding policy was selected.

A proposed speech preset is 16 kHz, FFT 512, window 400, hop 160, Hann window, 80 Mel bins, 0–8000 Hz, Slaney scale/normalization, centered constant padding, power features, and dB conversion. This is a configurable starting point, not a claim of optimality.

Log-Mel supports explicit natural log `ln(max(S, ε))` or dB. For power, dB is `10 log10(max(S, ε)/ref)`; for magnitude it is `20 log10(max(S, ε)/ref)`. Require positive floor/reference. Resolve a selected peak reference to an actual positive value and record it; handle silence deterministically. Expose optional `top_db` clipping and record whether it affects exported values or only display. A proposed power-dB preset uses `ref=1`, `ε=1e-10`, and `top_db=80`.

STFT frequency bins are `k × sample_rate/N`. With centered frames, frame coordinates are `m × hop/sample_rate`; without centering, label frame centers using the actual FFT window support. Keep source offsets separately when trims/segments shift the origin. Store Mel center frequencies and use bin-index or Mel spacing with truthful Hz ticks rather than uniform linear-Hz pixel assumptions. Feature normalization is separate from waveform normalization; baseline per-example normalization may use none or explicit per-channel/per-bin mean and variance over valid frames, with epsilon and fitted statistics recorded. Apply it before SpecAugment and exclude output padding.

## Augmentation algorithms and reproducibility

All stages have an explicit enabled flag and probability `p ∈ [0,1]`. Evaluate the gate once per stage/variant; `p=0` is an exact skip and `p=1` always participates. A participation event may still yield an identity, such as rate one. Record skips, actual samples, and failures separately.

| Method | Baseline definition and parameters | Length/edge behavior |
| --- | --- | --- |
| Speed perturbation | Rate `r > 0`; band-limited interpolation approximates `y[n] = x[rn]` at unchanged output sample rate. Allow a fixed rate, discrete choices, or bounded uniform sampling. | Target `round(T/r)` samples; pitch scales by `r`. Rate one is exact identity. Reject rates yielding empty output. |
| Time stretching | Pitch-preserving phase vocoder via librosa; positive rate, explicit FFT/window/hop settings. Same fixed/discrete/range control. | Target `round(T/r)`; approximate pitch preservation and possible transient artifacts must be documented. [librosa time stretching](https://librosa.org/doc/0.11.0/generated/librosa.effects.time_stretch.html) |
| White noise | Gaussian noise with independent samples/channels. Offer either RMS SNR in dB or absolute noise level in dBFS; record which mode. For SNR, scale realized noise to `RMS(x) × 10^(−SNR/20)` per channel. | Length unchanged. Silent channels in SNR mode skip with diagnostic; absolute noise mode can affect silence. Never silently renormalize afterward. |
| RIR | Linear convolution `y[n] = Σ h[j]x[n−j]`; user-provided RIR selection, optional unit-energy RIR normalization, wet/dry mix. Resample RIR to input rate explicitly. | Default keeps full tail (`T+H−1`); optional trim to input length is explicit. Mono RIR broadcasts across channels; channel-matched RIRs apply per channel. Reject other mappings/zero-energy normalization. |
| FadeOutIn | Research settings and exact envelope below; shared across channels. | Preserves sample rate, channels, count, and duration. |
| SpecAugment | Time/frequency masking on Mel/Log-Mel. Configure counts, maximum widths in bins/frames or explicit fractions, and fill policy. Sample width from `0..min(max_width, axis_size)` and valid starts uniformly. Shared mask positions across channels by default. | Shape unchanged. Zero width is a no-op; overlaps allowed. Zero, feature minimum, or explicit constant fill must be labeled in feature units. Default zero after optional feature normalization; zero in dB is not silence. Time warping is optional. |

RIR wet/dry mixing pads the dry waveform to the selected convolution extent before mixing. Normalization, tail trimming, and delay alignment must be separate explicit choices; no automatic direct-path alignment is assumed. RIR asset identity/hash belongs in provenance.

### FadeOutIn mathematical convention

Use the [SPEC research contract](SPEC.md#fadeoutin-research-contract): research configuration `(n_segments=16, ratio=0.02, p=1.0)`, with linear curves and zero minimum gain. Record the published constructor's different defaults `(4, 0.03)`. References: [paper](https://link.springer.com/article/10.1186/s13636-026-00451-8), [implementation](https://github.com/mengkedalaigit/FadeOutIn/blob/main/perturb.py).

Let `L=floor(ratio × T)`, `a=floor(L/2)`, and `b=L−a`. For `L ≥ 4`, the local envelope is:

- First half, `0 ≤ j < a`: `e[j] = 1 − j/(a−1)`.
- Second half, `0 ≤ j < b`: `e[a+j] = j/(b−1)`.

Thus both central samples are zero, both external endpoints are one, and odd lengths use the longer second half. For starts `s_i`, output is `y[c,n] = x[c,n] × product_i e_i[n]`, where each envelope is one outside its selected interval. Starts are sampled independently with replacement from `[0,T−L]`. Record them so the numeric envelope can be replayed independently of RNG implementation. Zero segments is identity; `L<4` skips with a diagnostic. These edge and multichannel policies are WaveForge decisions. Optional floor/curve controls must not be mislabeled as the original algorithm.

### Randomness and reproducibility boundary

Use NumPy generators with a documented, versioned seed derivation. Derive independent gate and parameter streams from a root seed plus content/source identity, segment ID, variant index, stable stage ID, and stream purpose through a stable cryptographic digest/SeedSequence convention. Never use Python's process-randomized `hash()` or module-global RNG state.

Stable stage IDs survive UI reordering; reordering can still change values because operations are noncommutative. Include the full configuration hash in provenance, not in a way that makes unrelated UI changes reroll parameters. Record realized masks, segment starts, rates, noise seeds, RIR identity, and RNG/algorithm versions. Preview can use the same source/variant context as batch for parity. A reroll changes the explicit root seed or variant identity.

Guarantee replay within the validated environment and tolerance-based numerical checks across supported environments; do not promise cross-platform bitwise identity for FFTs, decoders, or resamplers.

## Dataset execution and export

### Import and splitting

CSV/JSONL input records require an audio path and optionally source ID, group ID, label, transcript, and split. Paths resolve relative to the manifest directory; exports use relative paths. Preserve structured labels in JSONL; document CSV values as strings. Untimed transcripts remain text, not inferred alignments.

Hash source content and validate duplicate IDs, duplicate content, and conflicting metadata. Build indivisible groups from source lineage, exact-content equivalence, and supplied speaker/session groups. Assign groups deterministically before producing segments or variants. Preserve valid supplied splits; reject conflicts. A proposed automatic split is 80/10/10 with seed 0, approximated at group boundaries and reported as achieved counts. Reject impossible requested nonempty splits; users can explicitly set an unused split to zero. No automatic claim of speaker independence without group metadata.

Default to one augmented variant per training source plus its unaugmented baseline; validation/test produce baselines only. Allow variant count zero. Optional robustness variants for other splits must be an explicit choice and remain in their original split. Originals here mean augmentation-free outputs, not bypassing deterministic preprocessing/features.

Default variable-length output writes one tensor per item. Explicit padding/cropping records pre-policy and retained lengths; fixed segmentation records source offsets and segment IDs. Split before segmentation. Preserve utterance transcripts only for whole-utterance outputs. For cropped/segmented transcribed speech, require compatible segment annotations or block that combination; never attach a whole utterance transcript as if it described each segment. Detailed timestamp transformation remains outside the initial baseline.

### Worker lifecycle and bounded memory

Submit an immutable job snapshot to one local subprocess. Keep a small job descriptor and append-only per-item progress/events on disk, with atomic status updates. The UI polls by job ID and never starts duplicate jobs on rerun. Worker code must not call UI APIs. Process one source/variant at a time and release intermediates after export. Keep large directory/manifest imports disk-based rather than requiring all files to be uploaded into browser memory.

Metadata/split indexing may scale with record count; the bounded-memory promise concerns audio/tensor arrays. Guard individual file sizes, estimated decoded memory, and expansion factors from slow rates/RIR tails. Oversized files receive a diagnostic and require explicit trimming/segmentation or revised limits; arbitrary chunking cannot silently replace whole-recording DSP.

Continue after isolated item failures, recording stage/error and counts. Fail the job for invalid global configuration or unwritable destinations. Cancellation stops at an item boundary and finalizes the partial report. Worker death is detected by process/liveness state and marked interrupted. Completed items remain inspectable; automatic durable resume is optional and not promised.

### Tensor packaging and metadata

Use a fresh output directory per run. Write temporary artifacts in the destination filesystem, atomically finalize them, then append successful manifest records. A crash may leave unreferenced temporary/orphan files, but must not create false successful rows. Never overwrite an existing dataset implicitly.

Proposed layout: run-level `config.json`, `environment.json`, `manifest.jsonl`, `errors.jsonl`, `report.json`, and split directories containing uniquely identified per-item tensors. Repeated metadata can reference the run-level configuration; each manifest row still carries actual stage outcomes and sufficient identity/length information.

- `.npy`: one plain numerical array per item/selected representation, no object dtype or pickled metadata.
- `.npz`: one compressed archive per item, with named numeric arrays for selected representations and valid-length masks if requested. Avoid a whole-corpus archive requiring whole-corpus memory.
- `.pt`: a plain CPU tensor for one representation or a dictionary of tensors for multiple representations, loadable without custom classes; metadata remains JSON. Verify loading with the supported PyTorch safe tensor-loading options.

Include logical dimensions/axis order, dtype, valid and padded lengths, sample rate/feature coordinates or their reconstructible settings, source filenames/IDs/hashes, lineage/offsets, splits, labels/transcripts, configured and realized augmentation parameters, seeds, RIR identity, decoder/library versions, configuration/schema versions, and completion status. Data paths must remain usable after moving the output directory. Numerically validate successful artifacts and their manifest links. Image rendering never becomes the tensor source.

## UI and visualization

Organize one application into Import, Pipeline, Inspector, Dataset Builder, and Export views. Use forms or explicit Apply/Preview buttons for expensive processing. Retain validated configuration and selected run in session state. Cache only bounded preview data keyed by source identity, resolved config, and realization; invalidation marks stale output visibly. Job ownership/state lives beyond a script rerun.

Use the same arrays for statistics, plots, and export. Show decoded original and preprocessed baseline separately. Offer linked physical-time comparisons; do not stretch unequal durations onto an identical axis. Plot long waveforms using min/max aggregation, labeled as display reduction. For spectrograms, render a selected window or documented aggregation of the real matrix; retain full-resolution data for export.

Use common dB references and color ranges for comparable before/after plots; per-panel relative normalization must be explicit. Waveform methods can show transformed playback. Feature-only methods show the preceding waveform with a clear label, never a fabricated inverse waveform. Any playback gain is a display concern and must not change numerical results.

## Proposed repository structure

This is a future layout, not directories to create during documentation setup.

```text
waveforge/
  README.md, SPEC.md, PLAN.md, TASKS.md, AGENTS.md, LICENSE
  pyproject.toml, uv.lock
  src/waveforge/
    config/          # typed configuration, validation, schema compatibility
    audio/           # decoding, metadata, preprocessing
    features/        # STFT, Mel, log scaling, coordinates
    augmentations/   # six independently testable methods
    pipeline/        # execution, stage domains, provenance, RNG contexts
    datasets/        # import, identity, splits, worker jobs, length policies
    exports/         # serializers, manifests, atomic writes
    visualization/   # array-to-plot adapters
    ui/              # Streamlit views and state adapters
  tests/
    unit/, integration/, ui/, fixtures/
  examples/          # small licensed inputs and illustrative configurations
```

## Verification strategy

Tests accompany every roadmap stage. Use short generated silence, tones, impulses, ramps, and stereo signals; external fixtures must be small and licensed. Validate independent properties as well as comparisons against pinned library references. Specify absolute/relative tolerances per quantity and explain them.

- Ingestion: all required formats with supported decoders, multiple/no audio tracks, malformed inputs, metadata, source preservation, trim/channel/resample/normalization behavior.
- Features: expected sinusoid bin, frame count/coordinates, magnitude-to-power identity, dB ratio rules, silence floors, Mel support/normalization, short signals and invalid settings.
- Augmentations: rate-one identities, speed duration/pitch direction, stretch pitch tolerance, measured noise SNR, impulse RIR convolution/tail, exact FadeOutIn ramps/overlaps, and SpecAugment bounds/fill/shape.
- Reproducibility: same realization replay, reordered input lists, independent per-stage streams, probability boundaries, preview/batch parity, saved configuration reload.
- Dataset/export: group leakage assertions including duplicate files, count accounting, label integrity, all format round-trips, variable lengths, atomic write failures, cancellation/interruption, moved output directories.
- UI/integration: actionable errors, stale previews, stage selection, controls reaching core config, and reruns not duplicating jobs. Use Streamlit test support where possible plus a manual plot/playback checklist.
- Resource behavior: compare runs with increasing file counts at fixed maximum recording size; verify tensor memory does not grow with corpus size. Measure and publish RSS, hardware, dataset size/duration, and elapsed time before setting absolute performance gates.

Plan Ruff, mypy, and pytest in CI once the scaffold exists. Codec integrations need an explicit FFmpeg-enabled environment; skipped tests must be visible and cannot count as full format acceptance. No CI or test files are created by this documentation task.

## Open decisions and assumptions

| Item | Baseline/default | Resolution gate |
| --- | --- | --- |
| Dependency versions/platforms | Python 3.12 proposed; no versions claimed tested | T1.1 validates packages and platform support before lockfile commitment. |
| Resource limits | One worker, one active source/variant; reject oversized items | T5.3 sets initial configurable guards; T7.3 measures limits on declared hardware. |
| RIR assets | User-provided files with provenance; no bundled collection | T3.4 validates format/channel rules; bundling requires license review and a separate decision. |
| Timestamped annotations | Untimed labels/transcripts supported; reject unsupported time transformations | T5.1 documents import constraints; aligned formats need a later explicit design. |
| Research compatibility | Paper configuration, documented reference differences, independent implementation | T3.5 records reference revision and checks discrete envelope behavior; no training/accuracy claims. |

No database migration or deployed rollout is needed. Configuration and export schema identifiers are compatibility mechanisms. Future breaking changes require explicit migration/rejection behavior and documentation. The user has authorized this independent guided implementation; remaining acceptance work is recorded in TASKS.md.
