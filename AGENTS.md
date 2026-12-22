# WaveForge development

Read README.md and docs/AUDIO.md, inspect Git status and preserve user changes. Do not commit, push, publish or merge without a request.

- Launch with `uv run --locked --no-dev python app.py`. The browser assets are in `src/waveforge/web/`. Keep the loopback server separate from DSP. Both preview and batch export use `waveforge.studio.render`.
- Require exactly 10 seconds of decoded input. Preserve sample rates, channel axes, finite float32 data, deterministic per-file randomness and effect order. Retain all four preprocessing operations and six augmentations.
- Default to natural duration. Apply explicit end cropping or zero padding before extracting features in fixed mode. SpecAugment affects features only.
- Keep playback, plots and export synchronized. Block stale results during edits and failures. Process clips incrementally, report failures and never overwrite originals.
- Keep the interface approachable and responsive. Inspect the rendered app and test the full batch workflow with synthetic clips. Avoid unrelated research infrastructure.
- Use the lockfile and run the README checks. Preserve numerical regression coverage. The previous editor in tests/legacy is a test fixture only. Keep private recordings, generated outputs and credentials out of Git.
