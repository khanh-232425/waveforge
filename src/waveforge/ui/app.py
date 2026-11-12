"""Run with `waveforge` or `streamlit run src/waveforge/ui/app.py`."""

import hashlib
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import streamlit as st

from waveforge.audio import decode, probe
from waveforge.config import PipelineConfig
from waveforge.contracts import AudioBuffer, FeatureTensor
from waveforge.exports import export_preview
from waveforge.features import extract
from waveforge.pipeline import RunContext, run
from waveforge.ui.controls import config_controls
from waveforge.ui.dataset_view import dataset_view
from waveforge.visualization import feature_plot, playback, statistics, waveform_plot


def file_revision(path: str) -> tuple[int, int] | None:
    try:
        info = Path(path).stat()
        return info.st_size, info.st_mtime_ns
    except OSError:
        return None


def main() -> None:
    st.set_page_config(page_title="WaveForge", layout="wide")
    st.title("WaveForge")
    st.caption("Local audio processing → inspectable features → reproducible tensor datasets")
    if "config" not in st.session_state:
        st.session_state.config = PipelineConfig()
        st.session_state.revision = 0
        st.session_state.upload_dir = tempfile.TemporaryDirectory(prefix="waveforge-ui-")
        st.session_state.upload_paths = []
    imported, pipeline, inspector, builder, export_tab = st.tabs(
        ["Import", "Pipeline", "Inspector", "Dataset Builder", "Export"]
    )
    with imported:
        st.subheader("Choose a recording")
        uploads = st.file_uploader("Audio/video uploads", accept_multiple_files=True)
        if uploads:
            paths = []
            for upload in uploads:
                data = upload.getvalue()
                directory = (
                    Path(st.session_state.upload_dir.name) / hashlib.sha256(data).hexdigest()
                )
                directory.mkdir(exist_ok=True)
                path = directory / Path(upload.name).name
                if not path.exists():
                    path.write_bytes(data)
                paths.append(str(path))
            st.session_state.upload_paths = paths
        local_path = st.text_input(
            "Local audio/video path",
            help="Local paths avoid browser upload memory for large files.",
        )
        sources = st.session_state.upload_paths
        selected = st.selectbox("Uploaded recording", sources) if sources else ""
        source = local_path.strip() or selected
        track = int(st.number_input("Audio track (zero based)", min_value=0, value=0))
        source_id = st.text_input("Source ID override (match dataset manifest for preview parity)")
        variant = int(
            st.number_input("Variant index (0 = augmentation-free baseline)", min_value=0, value=1)
        )
        if st.button("Inspect tracks and metadata"):
            try:
                st.json(probe(Path(source)))
            except (ValueError, OSError) as exc:
                st.error(str(exc))
        st.caption(
            "Preview includes the whole recording within the configured memory "
            "guard. For a segment preview, use the dataset API with the same segment context."
        )
    pending: PipelineConfig | None = None
    with pipeline:
        st.subheader("Configure processing")
        saved = st.file_uploader("Load pipeline JSON", type=["json"], key="config_upload")
        if st.button("Load configuration") and saved:
            try:
                st.session_state.config = PipelineConfig.from_json(saved.getvalue().decode())
                st.session_state.revision += 1
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
        try:
            pending = config_controls(st.session_state.config, st.session_state.revision)
            st.download_button(
                "Save pipeline JSON", pending.to_json(), "pipeline.json", "application/json"
            )
            with st.expander("Advanced JSON (all configuration fields)"):
                text = st.text_area(
                    "Pipeline JSON",
                    pending.to_json(),
                    height=350,
                    key=f"json-{st.session_state.revision}",
                )
                if st.button("Apply JSON"):
                    st.session_state.config = PipelineConfig.from_json(text)
                    st.session_state.revision += 1
                    st.rerun()
        except (ValueError, TypeError) as exc:
            st.error(f"Configuration needs attention: {exc}")
    with inspector:
        st.subheader("Preview and compare")
        individual = st.selectbox(
            "Preview scope", ["Full pipeline"] + ([s.id for s in pending.stages] if pending else [])
        )
        cfg = pending
        if cfg and individual != "Full pipeline":
            cfg = replace(
                cfg,
                stages=tuple(
                    replace(s, enabled=s.enabled and s.id == individual) for s in cfg.stages
                ),
            )
        signature = (
            source,
            file_revision(source),
            track,
            source_id,
            variant,
            cfg.identity if cfg else None,
            tuple(
                (s.rir_path, file_revision(s.rir_path))
                for s in cfg.stages
                if s.kind == "rir" and s.enabled
            )
            if cfg
            else (),
        )
        if st.button("Process preview", type="primary", disabled=cfg is None or not source):
            try:
                assert cfg is not None
                with st.spinner("Processing actual audio…"):
                    audio = decode(
                        source,
                        track=track,
                        source_id=source_id or None,
                        max_bytes=cfg.max_array_bytes,
                    )
                    result = run(
                        audio,
                        cfg,
                        RunContext(
                            audio.source_id, audio.metadata["content_sha256"], variant=variant
                        ),
                        retain=True,
                        augment=variant != 0,
                    )
                    st.session_state.preview = result
                    st.session_state.preview_config = cfg
                    st.session_state.preview_signature = signature
            except (ValueError, OSError, RuntimeError) as exc:
                st.error(f"Preview failed: {exc}")
        if "preview" in st.session_state:
            result = st.session_state.preview
            stale = st.session_state.preview_signature != signature
            if stale:
                st.warning(
                    "Preview is stale: settings or source changed. Process preview to update."
                )
            st.caption(
                f"Visible config: {result.provenance['config_sha256'][:16]} · "
                f"seed {result.provenance['root_seed']} · variant {result.provenance['variant']}"
            )
            st.json(result.stages["decoded"].metadata, expanded=False)
            name = st.selectbox("Inspect stage", list(result.stages))
            value = result.stages[name]
            st.json(statistics(value))
            channel_count = (
                value.samples.shape[0] if isinstance(value, AudioBuffer) else value.values.shape[0]
            )
            channel = int(
                st.number_input(
                    "Inspection channel", min_value=0, max_value=channel_count - 1, value=0
                )
            )
            if isinstance(value, AudioBuffer):
                st.plotly_chart(
                    waveform_plot(value, channel), width="stretch", key="selected-waveform"
                )
                sound, gain = playback(value)
                st.audio(sound, format="audio/wav")
                st.caption(
                    f"Playback-only gain {gain:.6g}; PCM16 playback does not "
                    f"alter exported float32 tensors."
                )
                try:
                    f = extract(
                        value,
                        st.session_state.preview_config.features,
                        st.session_state.preview_config.max_array_bytes,
                    )
                    st.plotly_chart(
                        feature_plot(f, channel), width="stretch", key="selected-features"
                    )
                except ValueError as exc:
                    st.info(
                        f"Spectrogram unavailable for this stage with current "
                        f"feature settings: {exc}"
                    )
            else:
                st.plotly_chart(
                    feature_plot(value, channel), width="stretch", key="selected-features"
                )
                st.info(
                    "Feature-domain output. The last waveform precedes "
                    "SpecAugment; no inverse waveform is fabricated."
                )
            if st.checkbox("Compare decoded original, preprocessed baseline, and final"):
                buffers = [result.stages["decoded"], result.stages["baseline"], result.waveform]
                maximum = max(float(np.max(np.abs(a.samples))) for a in buffers)
                features: list[FeatureTensor | None] = []
                for a in buffers[:2]:
                    try:
                        features.append(
                            extract(
                                a,
                                st.session_state.preview_config.features,
                                st.session_state.preview_config.max_array_bytes,
                            )
                        )
                    except ValueError:
                        features.append(None)
                features.append(result.features)
                present = [f for f in features if f is not None]
                limits = (
                    min(float(f.values.min()) for f in present),
                    max(float(f.values.max()) for f in present),
                )
                for i, (col, title, audio, feature) in enumerate(
                    zip(
                        st.columns(3),
                        [
                            "Decoded original",
                            "Preprocessed baseline",
                            "Final (waveform before feature masks)",
                        ],
                        buffers,
                        features,
                        strict=True,
                    )
                ):
                    with col:
                        st.markdown(f"**{title}**")
                        st.plotly_chart(
                            waveform_plot(
                                audio,
                                min(channel, audio.samples.shape[0] - 1),
                                amplitude=maximum or 1,
                            ),
                            width="stretch",
                            key=f"compare-w-{i}",
                        )
                        if feature is not None:
                            st.plotly_chart(
                                feature_plot(
                                    feature,
                                    min(channel, feature.values.shape[0] - 1),
                                    limits=limits,
                                ),
                                width="stretch",
                                key=f"compare-f-{i}",
                            )
                st.caption(
                    "Shared color limits in numerical feature units. Peak "
                    "references and per-example normalization, if selected, "
                    "are resolved separately for each panel; inspect metadata for those values."
                )
            st.json(result.provenance, expanded=False)
    with builder:
        dataset_view(pending)
    with export_tab:
        st.subheader("Export the visible preview")
        st.caption(
            "Numerical files are saved locally with config, environment and provenance. "
            "Existing directories are never overwritten."
        )
        export_format = st.selectbox("Preview export format", ["npz", "npy", "pt"])
        export_output = st.selectbox("Preview tensors", ["features", "waveform", "both"])
        export_path = st.text_input("New preview export directory")
        ready = "preview" in st.session_state and st.session_state.preview_signature == signature
        if not ready:
            st.info("Process a current preview before exporting.")
        if st.button("Export preview tensors", disabled=not ready or not export_path):
            try:
                destination = export_preview(
                    Path(export_path),
                    st.session_state.preview,
                    st.session_state.preview_config,
                    export_format,
                    export_output,
                )
                st.success(f"Exported tensors and metadata to {destination.resolve()}")
            except (ValueError, OSError) as exc:
                st.error(f"Export failed: {exc}")


if __name__ == "__main__":
    main()
