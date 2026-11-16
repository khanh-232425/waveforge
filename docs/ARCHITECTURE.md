# Guided implementation record

This independent implementation starts from documentation-only commit
`2cceec13bce54247f83c85c88f3146891254617d` originally on branch
`experiment/waveforge-guided-ui`, now prepared for publication as `waveforge_v1`. No original or Argon application code was copied.

## Architecture decisions

- Python 3.12, Streamlit, NumPy, SciPy, librosa, SoundFile, Plotly, Pydantic.
  PyTorch is an optional installation extra used only for `.pt` interchange.
- Five screens follow the requested workflow: Data selection, Pipeline library,
  Workspace, Review & run, Results. The former dashboard navigation in PLAN is
  superseded for this branch. No separate web API or JavaScript build is needed.
- Small modules implement the planned package boundaries. The numerical engine,
  configuration, disk worker, and serializers have no Streamlit imports.
- Frozen Pydantic models validate schema version 1 and reject unknown fields.
  The worker reads a serialized immutable snapshot. Jobs never read live UI state.
- Pipeline files use opaque UUID filenames under `.cache/waveforge/pipelines/`.
  User-visible names never become filesystem paths. The location can be changed
  with `WAVEFORGE_DATA`. Pipeline JSON contains no samples/tensors.
- `Editor` holds saved configuration, applied draft, and unapplied stage edits.
  Save-stage only changes the draft. Save-pipeline requires confirmation against
  the current configuration identity. Invalid or stale confirmations cannot save.
- One occurrence of each technique is supported; its kind is its stable stage ID.
  Disabled stages remain in provenance. Reordering never changes RNG identities.
- The default Mel count is 64, with FFT 512/window 400/hop 160, preserved source
  rate/channels, centered constant padding, power Log-Mel, floor `1e-10`, dB
  reference 1, and no top-dB clipping. These are app defaults, not a paper preset.
- RIR paths are user-supplied local assets. Configurations can be reused across
  datasets; moving to a different workstation may require updating RIR paths.

## Numerical conventions

Waveforms are float32 `[C,T]`, features float32 `[C,F,K]`, retained complex STFT
is complex64. Source buffers are not mutated. Finite nonempty arrays are required.
Trim indices use floor on source seconds and an exclusive end; absent end preserves
the exact decoded length. Channel downmix is an arithmetic mean. Normalization
uses one gain across channels. Silence is an explicitly reported identity.

Resampling uses `soxr_hq`, no energy scaling, and round-to-nearest/ties-to-even
target length. Speed changes nominal duration and pitch at unchanged output rate.
Time stretching uses the librosa phase vocoder with explicit Hann/FFT/hop/centering
and target `round(T/rate)`; transient artifacts are possible. Rate one is exact.

Features use unnormalized windowed DFT magnitude/power, Slaney or HTK Mel scales,
optional Slaney area normalization, explicit floor/reference/log/clipping, and
optional per-bin standardization over valid frames with denominator floor `1e-8`.
Empty Mel filters are rejected. Centered time coordinates are `frame*hop/sr`;
noncentered coordinates include `n_fft/2`. Source offsets are separate metadata.
The natural-log option uses `ln(max(S,floor))`; the reference applies only to dB.

White noise is Gaussian and independently generated per channel; realized RMS
is scaled exactly to the selected SNR or absolute dBFS. SNR mode preserves silent
channels. No method silently clips peaks. Playback gain is display-only.

RIR convolution is full linear convolution with optional per-channel unit-energy
normalization, mono broadcast/channel-matched mapping, wet/dry mix, and explicit
tail trim. No automatic delay alignment is applied. Zero-energy RIRs are rejected.

FadeOutIn uses 16 intervals, ratio 0.02, participation 1.0 when enabled. Intervals
use floor length, inclusive uniformly sampled starts with replacement, and
endpoint-inclusive linear ramps to zero and back. Overlaps multiply. Lengths
under four samples skip with a diagnostic; zero intervals is identity. No optional
nonzero floors or nonlinear curves are introduced. The published constructor's
4/0.03 defaults differ. Reference HEAD verified on 2026-11-16:
[`8879c8d0f26c7e9abb78bf84d1a4a42e4a56e270`](https://github.com/mengkedalaigit/FadeOutIn/tree/8879c8d0f26c7e9abb78bf84d1a4a42e4a56e270).
The implementation is derived independently from SPEC's mathematical contract;
no reference code/assets are bundled and no bitwise equivalence or ASR gains are claimed.

SpecAugment masks Mel/Log-Mel only, shares mask positions across channels, and
records axis/start/width/fill. Widths are drawn inclusively from zero through the
bounded maximum. It has no waveform inverse. Zero in dB is not acoustic silence.

## Randomness and dataset integrity

Seed derivation v1 hashes JSON `[version, root, source, segment, variant, stage,
purpose]` with SHA-256, takes the first 128 bits big-endian, and initializes PCG64.
Gate and parameter streams are isolated. Configuration names/hashes are excluded
from RNG derivation but the configuration hash is recorded. Realized rates, noise
seeds, fade intervals, masks, RIR hashes, and gates accompany each output.
Reproducibility is within the locked environment; cross-platform bitwise identity
is not promised. Tests use exact equality for replay and appropriate tolerances
for mathematical/codec properties.

Splits union exact content and supplied groups transitively before derivatives.
Supplied split conflicts and duplicate IDs/annotation conflicts are rejected.
Groups are deterministically ordered and greedily assigned toward requested source
counts, with nonempty requested splits reserved. Ratios are approximate at group
boundaries. Tiny datasets need explicit unused splits set to zero (e.g. `1/0/0`).
Defaults: baseline plus one training-only variant; validation/test get baselines.

Length policy defaults to variable. Pad never truncates; crop is explicit. Segment
lengths are waveform samples after preprocessing and before augmentation; the last
segment is retained. Pad/crop lengths use the exported tensor's last axis (samples
or frames). Valid lengths and offsets are recorded. Whole-utterance transcripts
cannot be trimmed, segmented, or actually cropped without aligned annotations.
Timestamped annotation formats are rejected rather than guessed.

## Resource and lifecycle boundaries

One worker subprocess writes durable JSON status and per-item manifests. A fresh
destination is required. Cancellation stops at an item boundary. Dead workers are
marked interrupted when polled; no resume is promised. Changed source/RIR contents
are rejected. Item errors are isolated; storage/memory failures stop the run.

Default guards: 8 million scalar audio samples (all channels), 16 million STFT/Mel
elements, 256 MiB retained intermediate arrays per preview, at most 10,000 files
per folder scan. FFmpeg decodes to a bounded temporary WAV and rejects a sentinel
frame beyond the cap. Decode/probe timeouts are 120/30 seconds. These are guards,
not benchmark-backed throughput guarantees. Preview may also hold original,
baseline, final, and temporary arrays. Batch array retention is per source/variant;
record indexing and manifests scale with dataset count.

Tensor publication uses a temporary file and atomic no-overwrite hard-link
publication on the destination filesystem. Successful manifest rows are appended
and fsynced after publication. A crash can leave an unreferenced artifact, never a
successful row for an unpublished tensor. Network filesystems without hard-link
support fail clearly. Pipeline/status JSON uses same-directory atomic replacement.

## Verification status

Verification results and remaining acceptance work are recorded in [TASKS.md](../TASKS.md).
Do not interpret implemented code or an unchecked task as a completed acceptance gate.

The concrete validation record is [VERIFICATION.md](VERIFICATION.md): 53 passing tests,
type/lint/format checks, required-codec fixtures, a five-screen browser run, and a
5-versus-30-source RSS measurement. The local application defaults to loopback port
8551 to keep it separate from other WaveForge experiments.
