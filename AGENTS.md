# WaveForge development instructions

## Scope and workflow

Read [SPEC.md](SPEC.md), [PLAN.md](PLAN.md), and the relevant tasks in [TASKS.md](TASKS.md) before changing behavior. Inspect the repository and working tree first; preserve existing user changes. The current baseline is documentation only: do not assume planned files, dependencies, or features already exist.

Follow lightweight Spec-Driven Development:

1. Identify the requirement and task addressed by the current user request.
2. Resolve material ambiguity before implementing affected behavior; record reasonable low-risk assumptions.
3. Make the smallest coherent change, add meaningful validation, and update affected documentation.
4. Report what changed, which checks actually ran, and any limitations. Mark tasks complete only when their completion criteria are met.

A roadmap entry is not authorization to implement it. Honor the user's current scope, including documentation-only requests. Do not install dependencies during documentation-only work. Do not commit, push, publish, or deploy unless requested. Do not modify LICENSE or unrelated ignore/configuration rules as incidental cleanup.

## Coding and architecture

- Use clear Python names, type annotations on public/core boundaries, small cohesive functions, and documented data contracts. Use Ruff formatting/linting and mypy once configured.
- Follow the planned package boundaries. DSP functions must not import Streamlit or depend on UI session state. UI adapters must not contain alternative numerical implementations.
- Share one core pipeline across previews and datasets. Keep orchestration, decoding, visualization, and serialization separate from numerical transforms.
- Preserve explicit channel axes: waveforms `[C,T]`, features `[C,F,K]`. Do not silently squeeze dimensions, transpose axes, change dtype, downmix, or truncate.
- Prefer pure stage functions and explicit returned results. Do not mutate shared source buffers or modify source files. Make configuration immutable during a run.
- Use validated, versioned JSON-compatible configuration and metadata. Reject unsupported schema versions clearly. Do not introduce a web service, queue broker, training framework, or generic abstraction layer without a concrete requirement.

## Scientific and numerical correctness

- State units, domains, axis conventions, normalization, logarithm/reference/floor, length rounding, padding, and centering explicitly. Do not rely on hidden library defaults.
- Keep complex STFT, magnitude, power, log features, and display conversions distinct. Derive plot axes from actual data/settings. Never generate illustrative data and present it as processed output.
- Validate finite arrays, rates, shapes, parameter bounds, and stage order. Handle silence and short signals deliberately. Do not silently clip peaks, repair NaN/Inf, or reorder invalid pipelines.
- Distinguish speed perturbation from pitch-preserving time stretching. Do not fabricate waveform inversions of SpecAugment outputs.
- Preserve FadeOutIn's research definition and documented discrepancy: WaveForge research configuration uses 16 segments, 0.02 ratio, probability 1.0 when enabled; reference constructor defaults are 4 and 0.03. Follow the explicit envelope/overlap/short-segment policies in SPEC/PLAN. Label nonzero floors or alternate curves as extensions. Never claim ASR improvements or bitwise reference equivalence without evidence.
- Keep display reduction and playback gain separate from exported tensors. Compute statistics from the intended numerical stage, not a reduced visualization.
- Fit any future dataset-level learned statistics only on training data. Split source groups before producing derivatives. Treat content duplicates and supplied group IDs consistently to prevent leakage.
- Preserve untimed annotations; reject unsupported timestamp changes or transcript segmentation. Do not invent label alignments.

## Randomness and provenance

- Use explicit isolated generators and stable, versioned seed derivation. Never depend on global RNG state, iteration order, Python's randomized hash, or a widget rerun for random decisions.
- Derive source/segment/variant/stage contexts consistently in previews and batches. Record configured settings and realized rates, masks, fade locations, RIR identity, probability outcomes, and seeds.
- Record library/decoder versions and configuration/schema identity. Explain reproducibility tolerances; do not promise cross-platform bitwise equality without testing it.

## Tests and validation

- Add tests alongside behavior, not only in the final integration stage. Match effort to numerical and data-integrity risk; do not add tests that merely restate trivial implementation details.
- Use independent mathematical properties and small synthetic silence, impulse, tone, ramp, and stereo fixtures. Comparing a library call against itself is insufficient evidence.
- Test identities, boundaries, invalid settings, short/empty input, probability 0/1, repeatability, and relevant channel behavior. Specify justified absolute/relative tolerances.
- Verify config round-trips, preview/batch parity, group-safe splits, annotation preservation, all numerical export round-trips, partial writes, and accurate job status.
- Exercise required codecs in an explicitly provisioned environment. Report skips and missing binaries; a skipped codec test does not establish format support.
- Run applicable tests, Ruff, and type checks once available. Report exact checks performed; never claim an unrun test or planned feature works.
- Keep test assets small, generated where possible, and licensed. Do not commit private recordings, large datasets, model weights, or generated exports.

## Dependencies and external references

- Use the project dependency manifest and uv lockfile once established. Keep runtime and development dependencies distinct; avoid untracked ad hoc installs and unexplained upgrades.
- Validate Python 3.12 and selected package versions before claiming support. Record system prerequisites such as FFmpeg/ffprobe separately from Python dependencies.
- Add a dependency only when its benefit justifies maintenance and installation cost. Keep PyTorch scoped to tensor export unless an approved requirement changes that decision.
- Prefer primary documentation and original papers. Cite algorithm sources, document differences, and record reference revisions when implementation depends on them. Check licensing before copying code or bundling RIR/audio assets; a public repository is not automatically permission to copy.

## Batch execution and output integrity

- Process incrementally; do not hold a dataset's tensors or all stage outputs in memory. Account for unusually long recordings and augmentation expansion before allocating large arrays.
- Use argument-list subprocess calls and safe path handling. Do not interpolate filenames into shell commands.
- Publish artifacts atomically, then record successful manifest entries. Preserve accurate partial-error reports; never mark absent artifacts successful or overwrite outputs implicitly.
- Keep job state independent of Streamlit reruns and do not call UI APIs from workers. Preserve immutable run settings and cooperative cancellation behavior.

## Documentation and ambiguity

Keep SPEC as the product contract, PLAN as the technical rationale, TASKS as evidence-based progress, and README as the truthful public introduction. Distinguish essential requirements, optional enhancements, proposed defaults, and unresolved questions. Update linked documents when a scientific or interface decision changes.

Investigate discoverable facts before asking the user. Escalate ambiguities that affect scientific meaning, data loss, leakage, annotation semantics, public contracts, or substantial scope. Continue independent work where possible. For minor reversible implementation choices, choose a convention consistent with the plan and document it.

Avoid unrelated refactors, wholesale formatting, new release schemes, unnecessary dependencies, and speculative features. Preserve the MIT license and existing work. End with a concise summary of changes, verification, remaining questions, and the next scoped task; do not begin additional implementation without authorization.
